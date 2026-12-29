#include "vibecad/plan.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <set>
#include <tuple>

#include "vibecad/csg.hpp"
#include "vibecad/json.hpp"

namespace vibecad::plan {
namespace {

using csg::Part;
using csg::Scene;
using csg::Shape;
using json::Value;

constexpr float kPi = 3.14159265358979f;

std::string fmt(const char* f, double a = 0, double b = 0, double c = 0, double d = 0) {
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a, b, c, d);
    return buf;
}
float num(const Value& v, const char* key, float fallback) {
    const Value* x = v.get(key);
    return x && x->is_number() && std::isfinite(x->number) ? float(x->number) : fallback;
}
std::string str(const Value& v, const char* key) {
    const Value* x = v.get(key);
    return x && x->is_string() ? x->string : "";
}
std::vector<std::string> strs(const Value& v, const char* key) {  // a string or a list of strings
    std::vector<std::string> out;
    const Value* x = v.get(key);
    if (x && x->is_string()) out.push_back(x->string);
    if (x && x->is_array())
        for (const auto& s : x->array)
            if (s.is_string()) out.push_back(s.string);
    return out;
}
Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3 add(const Vec3& a, const Vec3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec3 scale(const Vec3& a, float s) { return {a[0] * s, a[1] * s, a[2] * s}; }
float length(const Vec3& a) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }
Vec3 cross(const Vec3& a, const Vec3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }

// ---- the plan ----

struct PartPlan {
    std::string id, kind, color, what, position;
    float above = -1;  // planned height of its middle above the ground; -1 = not given
    float size[3]{};   // planned long, high, wide; 0 = not given
};
struct Point {
    std::string name;
    float x = 0, y = 0;
    std::vector<std::string> joins;
    bool has(const std::string& id) const { return std::find(joins.begin(), joins.end(), id) != joins.end(); }
};
struct Plan {
    std::string object;
    float length = 0, height = 0, width = 0;
    std::vector<PartPlan> parts;
    std::vector<Point> points;
    std::vector<std::string> notes;
    std::map<std::string, std::string> renamed;  // merged points: old name -> kept name

    const PartPlan* part(const std::string& id) const {
        for (const auto& p : parts)
            if (p.id == id) return &p;
        return nullptr;
    }
    const Point* point(const std::string& name) const {
        const auto it = renamed.find(name);
        for (const auto& p : points)
            if (p.name == (it == renamed.end() ? name : it->second)) return &p;
        return nullptr;
    }
    std::vector<const Point*> of(const std::string& id) const {
        std::vector<const Point*> out;
        for (const auto& p : points)
            if (p.has(id)) out.push_back(&p);
        return out;
    }
    // Where the breakdown's words put a part in the side view; false if it did not say.
    bool rough(const PartPlan& p, float& x, float& y) const {
        static const std::map<std::string, float> kAlong{{"rear", 0.12f}, {"behind_middle", 0.33f}, {"middle", 0.5f}, {"ahead_of_middle", 0.67f}, {"front", 0.88f}};
        const auto it = kAlong.find(p.position);
        if (p.above < 0 || it == kAlong.end()) return false;
        x = it->second * length, y = p.above;
        if (p.kind == "wheel") x = std::clamp(x, std::min(y, length / 2), std::max(length - y, length / 2));  // inside the object
        return true;
    }
    float size() const { return std::max({length, height, width, 1.f}); }
};

bool contains(const std::string& s, const char* w) { return s.find(w) != std::string::npos; }

Plan parse_plan(const std::string& text) {
    const Value root = json::parse(text);
    Plan plan;
    plan.object = str(root, "object");
    plan.length = num(root, "length", 0), plan.height = num(root, "height", 0), plan.width = num(root, "width", 0);
    std::set<std::string> seen;
    if (const Value* ps = root.get("parts"); ps && ps->is_array())
        for (const auto& p : ps->array)
            if (const std::string id = str(p, "id"); !id.empty() && seen.insert(id).second)
                plan.parts.push_back({id, str(p, "kind"), str(p, "color"), str(p, "what"), str(p, "position"), num(p, "above_ground", -1), {num(p, "long", 0), num(p, "high", 0), num(p, "wide", 0)}});
    seen.clear();
    if (const Value* ps = root.get("points"); ps && ps->is_array())
        for (const auto& p : ps->array) {
            Point pt{str(p, "name"), num(p, "x", 0), num(p, "y", 0), {}};
            for (const auto& j : strs(p, "joins"))
                if (plan.part(j) && !pt.has(j)) pt.joins.push_back(j);
            if (!pt.name.empty() && !pt.joins.empty() && seen.insert(pt.name).second) plan.points.push_back(pt);
        }
    // Two names for one place: keep the first, with the joins of both.
    const float same = std::max(plan.size() * 0.012f, 3.f);
    for (size_t i = 0; i < plan.points.size(); ++i)
        for (size_t j = i + 1; j < plan.points.size();) {
            Point &a = plan.points[i], &b = plan.points[j];
            if (std::hypot(a.x - b.x, a.y - b.y) > same) { ++j; continue; }
            for (const auto& id : b.joins)
                if (!a.has(id)) a.joins.push_back(id);
            plan.renamed[b.name] = a.name;
            plan.points.erase(plan.points.begin() + long(j));
        }
    // Models mix up which end is the front. The point names say it: put the front at large x.
    float front = 0, back = 0, lo = 1e9f, hi = -1e9f;
    int nf = 0, nb = 0;
    for (const auto& p : plan.points) {
        const std::string all = p.name + " " + (p.joins.empty() ? "" : p.joins[0]);
        const bool f = contains(all, "front") || contains(all, "fork") || contains(all, "handlebar") || contains(all, "head_tube");
        const bool b = contains(all, "rear") || contains(all, "back");
        if (f && !b) front += p.x, ++nf;
        if (b && !f) back += p.x, ++nb;
        lo = std::min(lo, p.x), hi = std::max(hi, p.x);
    }
    if (nf && nb && front / nf < back / nb) {
        for (auto& p : plan.points) p.x = lo + hi - p.x;
        plan.notes.push_back("the side view was mirrored so that the front points to +x");
    }
    return plan;
}

bool on_axle(const std::string& kind) { return kind == "wheel" || kind == "disc" || kind == "belt"; }

// ---- parts -> primitives ----

// One solid. Wheels and discs are modelled lying flat (axis y) and stood up on a sideways axle.
struct Piece {
    Scene scene;
    Vec3 at{};
    char axis = 'y';  // where the local y axis points in the world: up, 'z' sideways, 'x' to the front

    Vec3 to_local(const Vec3& w) const {
        const Vec3 q = sub(w, at);
        return axis == 'z' ? Vec3{q[0], q[2], -q[1]} : axis == 'x' ? Vec3{-q[1], q[0], q[2]} : q;
    }
    Vec3 to_world(const Vec3& l) const { return add(at, axis == 'z' ? Vec3{l[0], -l[2], l[1]} : axis == 'x' ? Vec3{l[1], -l[0], l[2]} : l); }
    float distance(const Vec3& w) const { return csg::distance(scene, to_local(w)); }
};

struct Built {
    const PartPlan* plan = nullptr;
    std::vector<Piece> pieces;
    float half_width = 0;            // of one copy, along z (wheels, discs, belts)
    float centre_z = 0;              // where that copy sits
    float radius = 0;                // wheels, discs
    float thickest = 0;              // largest tube diameter
    std::vector<std::string> at;     // key points it is placed on
    std::vector<std::string> errors;

    float distance(const Vec3& w) const {
        float d = 1e9f;
        for (const auto& p : pieces) d = std::min(d, p.distance(w));
        return d;
    }
};

std::array<float, 3> color_of(const std::string& name) {
    const auto* c = csg::find_color(name);
    return c ? *c : *csg::find_color("steel");
}

Part prim(Shape shape, std::array<float, 3> size, Vec3 at, std::array<float, 3> color, bool cut = false) {
    Part p;
    p.shape = shape, p.size = size, p.at = at, p.color = color, p.cut = cut;
    p.world_to_local = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    return p;
}
// Turns the primitive's y axis into `dir`.
void aim(Part& p, const Vec3& dir) {
    const float l = length(dir);
    if (l < 1e-6f) return;
    const Vec3 y = scale(dir, 1 / l);
    Vec3 x = std::abs(y[2]) < 0.9f ? cross(y, {0, 0, 1}) : cross(y, {1, 0, 0});
    x = scale(x, 1 / length(x));
    const Vec3 z = cross(x, y);
    p.world_to_local = {x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2]};
}
void repeat(Part& p, int n) {
    if (n < 2) return;
    p.repeat = n;
    p.sector = 2 * kPi / n;
    p.sector_offset = std::atan2(p.at[2], p.at[0]);
}
Part rod(const Vec3& a, const Vec3& b, float d, std::array<float, 3> color) {
    const Vec3 v = sub(b, a);
    Part p = prim(Shape::Capsule, {d, length(v) + d, 0}, scale(add(a, b), 0.5f), color);
    aim(p, v);
    return p;
}

const std::array<float, 3> kRubber{0.09f, 0.09f, 0.1f}, kSteel{0.62f, 0.64f, 0.68f};

// ---- left/right spacing ----

bool flag(const Value& v, const char* key) {
    const Value* x = v.get(key);
    return x && x->type == Value::Type::Bool && x->boolean;
}
struct WheelSize { float diameter, width; };
// Wire-spoked wheels are thin; without the limit "700x25c" easily becomes a 250 mm tyre.
WheelSize wheel_size(const Plan& plan, const Value& spec) {
    const float D = std::clamp(num(spec, "diameter", 300), 10.f, plan.size());
    return {D, std::clamp(num(spec, "width", 30), D * 0.03f, D * (num(spec, "spokes", 0) >= 12 ? 0.08f : 0.35f))};
}
float tube_size(const Plan& plan, const Value& t) { return std::clamp(num(t, "diameter", 25), std::max(plan.size() * 0.012f, 3.f), std::max(plan.size() * 0.045f, 12.f)); }

// The model says what is single and what comes as a left/right pair. How far apart a pair has to be
// follows from what it must clear: a fork passes its wheel, table legs stand at the edge.
struct Layout {
    std::map<std::string, float> z;  // part id -> distance of its copies (or of the disc) from the middle plane
    float of(const std::string& id) const {
        const auto it = z.find(id);
        return it == z.end() ? 0 : it->second;
    }
};

// A disc with many teeth meshes with a chain or another gear, so it sits on a sideways axle whatever the spec says.
bool faces_front(const Value& spec) { return str(spec, "facing") == "front" && num(spec, "teeth", 0) < 20; }

Layout solve_layout(const Plan& plan, const Value& specs) {
    Layout out;
    std::map<std::string, std::pair<float, float>> reach;  // part -> how far it extends from the middle plane {pair, single}
    auto spec = [&](const PartPlan& pp) { return specs.get(pp.id); };
    for (const auto& pp : plan.parts)
        if (const Value* s = spec(pp); s && pp.kind == "wheel") {
            const float w = wheel_size(plan, *s).width;
            if (flag(*s, "pair")) out.z[pp.id] = std::max(plan.width / 2 - w / 2, w);
            reach[pp.id].first = out.of(pp.id) + w / 2;
        }
    for (const auto& pp : plan.parts) {
        const Value* s = spec(pp);
        if (!s || pp.kind != "tubes") continue;
        float d = 0, single = 0;
        if (const Value* ts = s->get("tubes"); ts && ts->is_array())
            for (const auto& t : ts->array) (flag(t, "pair") ? d : single) = std::max(flag(t, "pair") ? d : single, tube_size(plan, t));
        float hug = 0, z = std::max(plan.width / 2 - d / 2, d / 2);
        for (const Point* p : plan.of(pp.id))
            for (const auto& j : p->joins) {
                const PartPlan* o = plan.part(j);
                const Value* os = spec(*o);
                if (!os || o->kind != "wheel") continue;
                const float w = wheel_size(plan, *os).width;
                if (flag(*os, "pair")) z = std::min(z, std::max(out.of(j) - w / 2 - d / 2 - 6, d / 2));
                else hug = std::max(hug, w * 0.55f + d / 2 + 8);
            }
        if (hug > 0) z = hug;
        out.z[pp.id] = z;
        reach[pp.id] = {d > 0 ? z + d / 2 : 0, single / 2};
    }
    auto outer = [&](const Point* p, const std::string& self) {  // outermost material on this axle
        float r = 0;
        for (const auto& j : p->joins)
            if (j != self) r = std::max({r, reach[j].first, reach[j].second});
        return r;
    };
    for (const auto& pp : plan.parts)
        if (const Value* s = spec(pp); s && pp.kind == "disc" && !faces_front(*s)) {
            const float t = std::clamp(num(*s, "thickness", 6), 2.f, 60.f);
            const float r = std::clamp(num(*s, "diameter", 100), 2.f, plan.size()) / 2;
            float clear = 0;
            for (const Point* p : plan.of(pp.id)) {
                clear = std::max(clear, outer(p, pp.id));
                for (const auto& o : plan.parts) {  // tubes that pass in front of the disc without being joined to it
                    const Value* os = spec(o);
                    const Value* ts = os && o.kind == "tubes" ? os->get("tubes") : nullptr;
                    if (!ts || !ts->is_array()) continue;
                    for (const auto& q : ts->array) {
                        const Point *a = plan.point(str(q, "from")), *b = plan.point(str(q, "to"));
                        if (!a || !b) continue;
                        const float vx = b->x - a->x, vy = b->y - a->y, vv = vx * vx + vy * vy;
                        const float u = vv > 0 ? std::clamp(((p->x - a->x) * vx + (p->y - a->y) * vy) / vv, 0.f, 1.f) : 0;
                        const float d = tube_size(plan, q);
                        if (std::hypot(a->x + u * vx - p->x, a->y + u * vy - p->y) < r + d) clear = std::max(clear, flag(q, "pair") ? reach[o.id].first : d / 2);
                    }
                }
            }
            if (clear > 0) out.z[pp.id] = clear + t / 2 + 6;
        }
    for (const auto& pp : plan.parts)  // a belt and its discs run in one plane
        if (pp.kind == "belt") {
            float z = 0;
            std::vector<std::string> discs;
            for (const Point* p : plan.of(pp.id))
                for (const auto& j : p->joins)
                    if (plan.part(j)->kind == "disc") discs.push_back(j), z = std::max(z, out.of(j));
            for (const auto& d : discs) out.z[d] = z;
            out.z[pp.id] = z;
        }
    for (const auto& pp : plan.parts)
        if (const Value* s = spec(pp); s && (pp.kind == "block" || pp.kind == "ball" || pp.kind == "turned") && flag(*s, "pair")) {
            float round = 0;  // widest section of a turned part
            if (const Value* ss = s->get("sections"); ss && ss->is_array())
                for (const auto& q : ss->array) round = std::max({round, num(q, "bottom_diameter", 0), num(q, "top_diameter", 0)});
            const float w = pp.kind == "turned" ? std::clamp(round, 2.f, std::max(plan.width, 4.f)) : std::clamp(num(*s, pp.kind == "ball" ? "diameter" : "width", 50), 2.f, std::max(plan.width, 4.f));
            float z = std::max(plan.width / 2 - w / 2, w / 2);
            for (const Point* p : plan.of(pp.id))
                for (const auto& j : p->joins)
                    if (plan.part(j)->kind == "disc" && spec(*plan.part(j))) z = out.of(j) + w / 2 + 2;  // pedals: beside the disc
            out.z[pp.id] = z;
        }
    return out;
}

Built make_part(const Plan& plan, const PartPlan& pp, const Value& specs, const Layout& layout) {
    const Value& spec = *specs.get(pp.id);
    Built b;
    b.plan = &pp;
    const auto color = color_of(pp.color);
    const float big = plan.size() * 1.3f;
    auto size = [&](const char* key, float fallback) { return std::clamp(std::abs(num(spec, key, fallback)), 2.f, big); };
    auto where = [&](const std::string& name) -> const Point* {
        const Point* p = plan.point(name);
        if (!p) b.errors.push_back("there is no key point \"" + name + "\"");
        return p;
    };
    auto place = [&](const char* key) {
        std::vector<const Point*> out;
        for (const auto& n : strs(spec, key))
            if (const Point* p = where(n); p && std::find(out.begin(), out.end(), p) == out.end()) out.push_back(p), b.at.push_back(n);
        if (out.empty() && b.errors.empty()) b.errors.push_back("say which key point it sits on (\"at\")");
        return out;
    };
    // the z positions of a part: one in the middle, or a left and a right copy
    const float z = layout.of(pp.id);
    auto sides = [&](bool pair) { return pair && z > 0.5f ? std::vector<float>{z, -z} : std::vector<float>{0.f}; };

    if (pp.kind == "tubes") {
        Piece piece;
        std::set<std::tuple<const Point*, const Point*, bool>> drawn;
        std::map<const Point*, float> ends;
        std::set<const Point*> single;
        if (const Value* ts = spec.get("tubes"); ts && ts->is_array())
            for (const auto& t : ts->array) {
                const Point *p = where(str(t, "from")), *q = where(str(t, "to"));
                if (!p || !q) continue;
                if (p == q) continue;
                const float d = tube_size(plan, t);
                const bool pair = flag(t, "pair");
                if (!drawn.insert({std::min(p, q), std::max(p, q), pair}).second) continue;  // the same tube twice
                b.thickest = std::max(b.thickest, d);
                for (float s : sides(pair)) piece.scene.parts.push_back(rod({p->x, p->y, s}, {q->x, q->y, s}, d, color));
                for (const Point* e : {p, q}) {
                    b.at.push_back(e->name);
                    if (pair) ends[e] = std::max(ends[e], d);
                    else single.insert(e);
                }
            }
        // A long tube that sticks out with nothing under its end bends: on things with wheels, which carry a load, brace it.
        const bool rolls = std::any_of(plan.parts.begin(), plan.parts.end(), [](const PartPlan& o) { return o.kind == "wheel"; });
        std::map<const Point*, std::set<const Point*>> links;
        for (const auto& [a, c, pair] : drawn) links[a].insert(c), links[c].insert(a);
        for (const auto& [e, to] : links) {
            const Point* root = *to.begin();
            const bool held = std::any_of(e->joins.begin(), e->joins.end(), [&](const std::string& j) { return plan.part(j)->kind == "wheel" || (plan.part(j)->kind == "tubes" && j != pp.id); });
            if (!rolls || held || to.size() > 1 || e->y < plan.height * 0.1f || std::abs(e->x - root->x) < plan.length * 0.25f) continue;
            const Point* brace = nullptr;  // the nearest other point below it
            for (const Point* o : plan.of(pp.id))
                if (o != e && o != root && o->y < e->y && (!brace || std::hypot(o->x - e->x, o->y - e->y) < std::hypot(brace->x - e->x, brace->y - e->y))) brace = o;
            if (brace)
                b.errors.push_back("the tube from " + root->name + " to " + e->name + fmt(" sticks out %.0f mm without support. Add a tube from ", std::abs(e->x - root->x)) + e->name + " down to " + brace->name + " and keep the others");
        }
        // a crossbar ties a pair together wherever it meets something else, unless an axle runs there
        for (const auto& [e, d] : ends) {
            const bool axle = std::any_of(e->joins.begin(), e->joins.end(), [&](const std::string& j) { return on_axle(plan.part(j)->kind); });
            const bool in_wheel = std::any_of(plan.points.begin(), plan.points.end(), [&](const Point& w) {
                return std::any_of(w.joins.begin(), w.joins.end(), [&](const std::string& j) {
                    const Value* o = plan.part(j)->kind == "wheel" ? specs.get(j) : nullptr;
                    return o && !flag(*o, "pair") && std::hypot(w.x - e->x, w.y - e->y) < wheel_size(plan, *o).diameter / 2 + d;
                });
            });
            if (!axle && !in_wheel && (e->joins.size() > 1 || single.count(e))) piece.scene.parts.push_back(rod({e->x, e->y, -z}, {e->x, e->y, z}, d, color));
        }
        if (piece.scene.parts.empty() && b.errors.empty()) b.errors.push_back("it has no tubes");
        if (!piece.scene.parts.empty()) b.pieces.push_back(piece);
    } else if (pp.kind == "bent_bar") {
        const float d = std::clamp(num(spec, "diameter", 25), 3.f, big / 4);
        for (const Point* p : place("at")) {
            Piece piece;
            piece.at = {p->x, p->y, 0};
            Vec3 last{0, 0, 0};
            if (const Value* path = spec.get("path"); path && path->is_array())
                for (const auto& s : path->array) {
                    const float far = std::max(plan.size() * 0.2f, 40.f);  // a handle, not a second frame
                    const Vec3 next{std::clamp(num(s, "forward", 0), -far, far), std::clamp(num(s, "up", 0), -far, far),
                                    std::clamp(std::abs(num(s, "side", 0)), 0.f, std::max(plan.width / 2, 20.f))};
                    if (length(sub(next, last)) < 1) continue;
                    for (float m : {1.f, -1.f})
                        piece.scene.parts.push_back(rod({last[0], last[1], last[2] * m}, {next[0], next[1], next[2] * m}, d, color));
                    last = next;
                }
            if (piece.scene.parts.empty()) b.errors.push_back("its path needs at least one point away from the start");
            else b.pieces.push_back(piece);
        }
    } else if (pp.kind == "wheel") {
        const auto [D, w] = wheel_size(plan, spec);
        const int spokes = int(std::clamp(num(spec, "spokes", 0), 0.f, 48.f));
        b.radius = D / 2, b.half_width = w / 2, b.centre_z = flag(spec, "pair") ? z : 0;
        const float tube = std::min(w, D * 0.22f), rim_out = D - 1.5f * tube, hub = std::clamp(D * 0.09f, 12.f, 90.f);
        Scene s;
        if (w > tube) s.parts.push_back(prim(Shape::Cylinder, {D, w * 0.92f, 0}, {0, 0, 0}, kRubber));  // wide caster
        else s.parts.push_back(prim(Shape::Torus, {D - tube, tube, 0}, {0, 0, 0}, kRubber));
        if (w <= tube) {
            const float rim_in = rim_out * (D > 400 ? 0.86f : 0.8f);
            s.parts.push_back(prim(Shape::Cylinder, {rim_out, tube * 0.75f, 0}, {0, 0, 0}, color));
            if (spokes >= 3) {
                s.parts.push_back(prim(Shape::Cylinder, {rim_in, D, 0}, {0, 0, 0}, color, true));
                const float r = rim_in / 2, thick = spokes >= 12 ? std::max(D * 0.006f, 2.5f) : std::max(D * 0.04f, 6.f);
                Part sp = prim(Shape::Capsule, {thick, r + thick, 0}, {r / 2, 0, 0}, kSteel);
                aim(sp, {1, 0, 0});
                repeat(sp, spokes);
                s.parts.push_back(sp);
            }
        }
        s.parts.push_back(prim(Shape::Cylinder, {hub, w * 1.1f, 0}, {0, 0, 0}, kSteel));
        for (const Point* p : place("at"))
            for (float side : sides(flag(spec, "pair"))) b.pieces.push_back({s, {p->x, p->y, side}, 'z'});
    } else if (pp.kind == "disc") {
        const float D = size("diameter", 100), t = std::clamp(num(spec, "thickness", 6), 2.f, 60.f);
        const bool facing = faces_front(spec);
        const float off = facing ? 0 : z;
        const int teeth = int(std::clamp(num(spec, "teeth", 0), 0.f, 72.f));
        b.radius = D / 2, b.half_width = t / 2, b.centre_z = off;
        Scene s;
        if (teeth >= 6) {
            const float h = std::min(kPi * D / teeth * 0.6f, D * 0.12f);
            s.parts.push_back(prim(Shape::Cylinder, {D - 2 * h, t, 0}, {0, 0, 0}, color));
            Part tooth = prim(Shape::Box, {2 * h, t, kPi * D / teeth * 0.45f}, {D / 2 - h, 0, 0}, color);
            repeat(tooth, teeth);
            s.parts.push_back(tooth);
        } else {
            s.parts.push_back(prim(Shape::Cylinder, {D, t, 0}, {0, 0, 0}, color));
        }
        if (D > 90 && teeth >= 6 && !facing) {  // lightening holes
            Part hole = prim(Shape::Cylinder, {D * 0.22f, t * 3, 0}, {D * 0.28f, 0, 0}, color, true);
            repeat(hole, 5);
            s.parts.push_back(hole);
        }
        for (const Point* p : place("at")) b.pieces.push_back({s, {p->x, p->y, off}, facing ? 'x' : 'z'});
    } else if (pp.kind == "belt") {
        const auto from = place("from"), to = place("to");
        const float t = std::clamp(num(spec, "thickness", 8), 2.f, 40.f), off = z;
        auto around = [&](const std::vector<const Point*>& ps) {  // the disc it runs around
            float d = 60;
            if (!ps.empty())
                for (const auto& j : ps[0]->joins)
                    if (const Value* o = specs.get(j); o && plan.part(j)->kind == "disc") d = std::clamp(num(*o, "diameter", 60), 5.f, big);
            return d;
        };
        const float d1 = around(from), d2 = around(to);
        b.half_width = t / 2, b.centre_z = off;
        if (!from.empty() && !to.empty()) {
            const Point *p = from[0], *q = to[0];
            const float L = std::hypot(q->x - p->x, q->y - p->y);
            if (L < std::abs(d1 - d2) / 2 + 1) {
                b.errors.push_back("its two ends are too close together");
            } else {  // two straight runs tangent to both circles, and an arc of short links around each
                Piece piece;
                const float base = std::atan2(q->y - p->y, q->x - p->x), open = std::acos(std::clamp((d1 - d2) / 2 / L, -1.f, 1.f));
                auto on = [&](const Point* c, float r, float a) { return Vec3{c->x + r * std::cos(a), c->y + r * std::sin(a), off}; };
                for (float s : {1.f, -1.f})
                    piece.scene.parts.push_back(rod(on(p, d1 / 2, base + s * open), on(q, d2 / 2, base + s * open), t, color));
                auto arc = [&](const Point* c, float r, float a0, float a1) {
                    const int n = 10;
                    for (int i = 0; i < n; ++i)
                        piece.scene.parts.push_back(rod(on(c, r, a0 + (a1 - a0) * i / n), on(c, r, a0 + (a1 - a0) * (i + 1) / n), t, color));
                };
                arc(p, d1 / 2, base + open, base + 2 * kPi - open);
                arc(q, d2 / 2, base - open, base + open);
                b.pieces.push_back(piece);
            }
        }
    } else if (pp.kind == "block") {
        const float l = size("length", 100), h = size("height", 50), w = size("width", 100);
        const std::string anchor = str(spec, "anchor");
        const float dy = anchor == "bottom" ? h / 2 : anchor == "top" ? -h / 2 : 0;
        const float tilt = std::clamp(num(spec, "tilt", 0), -80.f, 80.f) * kPi / 180;
        b.half_width = w / 2, b.centre_z = flag(spec, "pair") ? z : 0;
        for (const Point* p : place("at"))
            for (float side : sides(flag(spec, "pair"))) {
                Piece piece;
                piece.at = {p->x, p->y, side};
                const Vec3 up{-std::sin(tilt), std::cos(tilt), 0};
                Part box = prim(Shape::Box, {l, h, w}, scale(up, dy), color);
                aim(box, up);
                box.round = std::min({std::clamp(num(spec, "round", 0), 0.f, big), l * 0.47f, h * 0.47f, w * 0.47f});
                if (spec.get("hollow") && spec.get("hollow")->boolean && h > 30) {  // an open box or tray
                    piece.scene.parts.push_back(box);
                    const float wall = std::clamp(std::min(l, w) * 0.04f, 3.f, 12.f);
                    Part in = prim(Shape::Box, {l - 2 * wall, h, w - 2 * wall}, scale(up, dy + wall), color, true);
                    aim(in, up);
                    in.round = std::max(box.round - wall, 0.f);
                    piece.scene.parts.push_back(in);
                } else {
                    piece.scene.parts.push_back(box);
                }
                b.pieces.push_back(piece);
            }
    } else if (pp.kind == "turned") {
        std::vector<std::array<float, 3>> secs;
        float total = 0;
        if (const Value* ss = spec.get("sections"); ss && ss->is_array())
            for (const auto& s : ss->array) {
                secs.push_back({std::clamp(num(s, "bottom_diameter", 50), 2.f, big), std::clamp(num(s, "top_diameter", 50), 2.f, big),
                                std::clamp(num(s, "height", 20), 2.f, big)});
                total += secs.back()[2];
            }
        if (secs.empty()) b.errors.push_back("it has no sections");
        const std::string anchor = str(spec, "anchor");
        std::vector<std::pair<const Point*, float>> spots;
        for (const Point* p : place("at"))
            for (float side : sides(flag(spec, "pair"))) spots.push_back({p, side});
        if (pp.size[0] > 0 && !b.at.empty()) {  // copies at several points, although the part was planned smaller: keep the planned place
            float lo = 1e9f, hi = -1e9f, x, y;
            for (const auto& s : spots) lo = std::min(lo, s.first->x), hi = std::max(hi, s.first->x);
            if (hi - lo > pp.size[0] * 1.6f && plan.rough(pp, x, y)) {
                const Point* near = spots[0].first;
                for (const auto& s : spots)
                    if (std::hypot(s.first->x - x, s.first->y - y) < std::hypot(near->x - x, near->y - y)) near = s.first;
                spots.erase(std::remove_if(spots.begin(), spots.end(), [&](const auto& s) { return s.first != near; }), spots.end());
            }
        }
        for (const auto& [p, side] : spots) {
            if (secs.empty()) break;
            Piece piece;
            piece.at = {p->x, p->y, side};
            if (str(spec, "axis") == "forward") piece.axis = 'x';
            float y = anchor == "top" ? -total : anchor == "center" ? -total / 2 : 0;
            for (const auto& s : secs) {
                piece.scene.parts.push_back(prim(Shape::Cone, {s[0], s[1], s[2]}, {0, y + s[2] / 2, 0}, color));
                y += s[2];
            }
            b.pieces.push_back(piece);
        }
    } else if (pp.kind == "ball") {
        const float d = size("diameter", 50);
        for (const Point* p : place("at"))
            for (float side : sides(flag(spec, "pair"))) {
                Piece piece;
                piece.at = {p->x, p->y, side};
                piece.scene.parts.push_back(prim(Shape::Sphere, {d, 0, 0}, {0, 0, 0}, color));
                b.pieces.push_back(piece);
            }
    } else {
        b.errors.push_back("unknown kind \"" + pp.kind + "\"");
    }
    return b;
}

// ---- meshing: marching cubes on a grid that skips the space far from the surface ----

Mesh mesh_scene(const Scene& scene, int n) {
    Vec3 lo, hi;
    csg::bounds(scene, lo, hi);
    Vec3 tlo, thi;
    csg::tight_bounds(scene, tlo, thi);
    for (int d = 0; d < 3; ++d) lo[d] = std::max(lo[d], tlo[d]), hi[d] = std::min(hi[d], thi[d]);
    const Vec3 c = scale(add(lo, hi), 0.5f);
    const float half = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]}) / 2 * (1 + 4.f / n) + 0.5f;
    Grid g{n, -half, half, std::vector<float>(size_t(n + 1) * (n + 1) * (n + 1))};
    const float h = g.step();
    constexpr int B = 8;  // blocks of 8^3 lattice points; a distance field tells when a block is empty
    const int m = n + 1, blocks = (m + B - 1) / B;
    const float reach = h * B * 0.5f * 1.7321f + h;
    auto f = [&](int i, int j, int k) { return csg::distance(scene, {c[0] - half + i * h, c[1] - half + j * h, c[2] - half + k * h}); };
#pragma omp parallel for collapse(2) schedule(dynamic)
    for (int bk = 0; bk < blocks; ++bk)
        for (int bj = 0; bj < blocks; ++bj)
            for (int bi = 0; bi < blocks; ++bi) {
                const Vec3 mid{c[0] - half + (bi * B + (B - 1) * 0.5f) * h, c[1] - half + (bj * B + (B - 1) * 0.5f) * h,
                               c[2] - half + (bk * B + (B - 1) * 0.5f) * h};
                const float d = csg::distance(scene, mid);
                const bool far = std::abs(d) > reach;
                for (int k = bk * B; k < std::min(m, (bk + 1) * B); ++k)
                    for (int j = bj * B; j < std::min(m, (bj + 1) * B); ++j)
                        for (int i = bi * B; i < std::min(m, (bi + 1) * B); ++i) {
                            float v = far ? d : f(i, j, k);
                            if (i == 0 || j == 0 || k == 0 || i == n || j == n || k == n) v = std::max(v, 1e-3f);
                            g.values[(size_t(k) * m + j) * m + i] = v;
                        }
            }
    Mesh mesh = marching_cubes(g);
    for (Vec3& v : mesh.vertices) v = add(v, c);
    return mesh;
}

Vec3 color_at(const Scene& scene, const Vec3& q) {
    const Part* best = nullptr;
    float bd = 1e9f;
    for (const Part& p : scene.parts) {
        if (p.cut) continue;
        const float d = std::abs(csg::part_distance(p, q));
        if (d < bd) bd = d, best = &p;
    }
    return best ? Vec3{best->color[0], best->color[1], best->color[2]} : Vec3{0.6f, 0.6f, 0.6f};
}

void append(Mesh& to, std::vector<Vec3>& colors, const Mesh& from, const Piece& piece) {
    const uint32_t base = uint32_t(to.vertices.size());
    for (const Vec3& v : from.vertices) to.vertices.push_back(piece.to_world(v)), colors.push_back(color_at(piece.scene, v));
    for (const auto& t : from.triangles) to.triangles.push_back({t[0] + base, t[1] + base, t[2] + base});
}

void grow(Vec3& lo, Vec3& hi, const std::vector<Vec3>& vs) {
    for (const Vec3& v : vs)
        for (int d = 0; d < 3; ++d) lo[d] = std::min(lo[d], v[d]), hi[d] = std::max(hi[d], v[d]);
}

std::map<std::string, Built> make_all(const Plan& plan, const std::string& specs_json, std::map<std::string, std::string>& problems) {
    std::map<std::string, Built> out;
    const Value specs = json::parse(specs_json);
    const Layout layout = solve_layout(plan, specs);
    for (const auto& pp : plan.parts) {
        const Value* s = specs.get(pp.id);
        if (!s || !s->is_object()) continue;
        Built b = make_part(plan, pp, specs, layout);
        if (!b.errors.empty()) {
            std::string e;
            for (const auto& x : b.errors) e += (e.empty() ? "" : "; ") + x;
            problems[pp.id] = e;
        }
        if (!b.pieces.empty()) out[pp.id] = b;
    }
    return out;
}

// Wheels and discs reach out along their axle to whatever holds them at that key point (a fork, a
// frame, a crank). The model decides where the holder is; the engine only makes the axle long enough.
void fit_axles(const Plan& plan, std::map<std::string, Built>& all, std::vector<std::string>& notes) {
    for (auto& [id, b] : all) {
        if (b.plan->kind != "wheel" && b.plan->kind != "disc") continue;
        if (b.pieces[0].axis != 'z') continue;
        float reach = 0;
        for (const auto& name : b.at) {
            const Point* p = plan.point(name);
            for (const auto& other : p->joins) {
                auto it = all.find(other);
                if (other == id || it == all.end() || it->second.plan->kind == "belt") continue;
                for (float z = 0; z <= plan.width * 0.75f + 1; z += 2)  // first material along the axle, going outwards
                    if (std::min(it->second.distance({p->x, p->y, z}), it->second.distance({p->x, p->y, -z})) <= 0) {
                        reach = std::max(reach, z);
                        break;
                    }
            }
        }
        const float need = b.plan->kind == "wheel" ? std::max(reach - b.centre_z, 0.f) : 0;
        const float d = std::clamp(b.radius * 0.1f, 5.f, 30.f);
        if (b.plan->kind == "wheel" && (need > b.half_width || reach < b.centre_z - b.half_width)) {
            const float inner = b.centre_z > 0.5f ? std::min(reach, b.centre_z) : 0;  // a left/right pair shares one axle
            const float half = b.centre_z > 0.5f ? std::max(b.centre_z, reach) : need;
            for (auto& piece : b.pieces) {
                Part axle = prim(Shape::Cylinder, {d, 0, 0}, {0, 0, 0}, kSteel);
                if (b.centre_z > 0.5f) {
                    const float len = half - inner + d;
                    axle.size[1] = len;
                    axle.at[1] = (piece.at[2] > 0 ? 1 : -1) * ((half + inner) / 2 - b.centre_z);
                } else {
                    axle.size[1] = 2 * half + d;
                }
                piece.scene.parts.push_back(axle);
            }
            notes.push_back(id + ": axle fitted to reach the part that holds it");
        } else if (b.plan->kind == "disc" && std::abs(b.centre_z) > reach + b.half_width) {
            for (auto& piece : b.pieces) {
                const float len = std::abs(b.centre_z) - reach + d;
                Part axle = prim(Shape::Cylinder, {d * 1.4f, len, 0}, {0, 0, 0}, kSteel);
                axle.at[1] = (b.centre_z > 0 ? -1 : 1) * len / 2;
                piece.scene.parts.push_back(axle);
            }
            notes.push_back(id + ": shaft fitted to reach the part that holds it");
        }
    }
}

}  // namespace

std::string check_breakdown(const std::string& text) {
    std::vector<std::string> bad;
    const Plan plan = parse_plan(text);
    float top = 0, bottom = 1e9f;
    std::string highest;
    int discs = 0, belts = 0, wheels = 0;
    for (const auto& p : plan.parts) {
        const float hi = p.above + p.size[1] / 2;
        if (hi > top) top = hi, highest = p.id;
        bottom = std::min(bottom, p.above - p.size[1] / 2);
        discs += p.kind == "disc", belts += p.kind == "belt", wheels += p.kind == "wheel";
        if (p.kind == "wheel" && p.size[1] > 0 && std::abs(p.size[0] - p.size[1]) > p.size[1] * 0.2f)
            bad.push_back(p.id + fmt(" is a wheel, so it is as high as it is long (now %.0f and %.0f).", p.size[0], p.size[1]));
    }
    for (const auto& p : plan.parts)
        for (const char* flat : {"seat", "saddle", "top", "deck", "board", "plate", "shelf", "tray"})
            if (p.kind == "block" && contains(p.id, flat) && p.size[1] > 0.4f * std::min(p.size[0], p.size[2])) {
                bad.push_back(p.id + fmt(" is %.0f long, %.0f wide and %.0f high, but it is a flat part: \"high\" is its thickness.", p.size[0], p.size[2], p.size[1]));
                break;
            }
    if (plan.height <= 0 || plan.length <= 0 || plan.width <= 0) bad.push_back("give the length, height and width of the object.");
    else if (top < plan.height * 0.72f || top > plan.height * 1.3f)
        bad.push_back(fmt("the object is %.0f mm high, but its highest part (", plan.height) + highest + fmt(") ends at %.0f mm. above_ground is the height of the middle of a part above the ground, not its thickness.", top));
    if (!wheels && bottom > std::max(plan.height * 0.12f, 20.f)) bad.push_back(fmt("nothing reaches the ground: the lowest part starts at %.0f mm.", bottom));
    if (belts && discs < 2) bad.push_back("a belt or chain runs around two discs: add both discs as parts, or leave the belt out.");
    if (bad.empty()) return "";
    std::string s = "The parts list has problems. Fix them and return the whole corrected JSON:";
    for (const auto& b : bad) s += "\n- " + b;
    return s;
}

PlanCheck check_plan(const std::string& text) {
    PlanCheck out;
    Plan plan;
    try {
        plan = parse_plan(text);
    } catch (const json::ParseError& e) {
        out.problems.push_back(std::string("the plan is not valid JSON: ") + e.what());
        out.feedback = out.problems[0];
        return out;
    }
    out.notes = plan.notes;
    auto bad = [&](const std::string& s) { out.problems.push_back(s); };
    if (plan.points.size() < 2) bad("give at least two key points");
    for (const auto& pp : plan.parts) {
        const auto pts = plan.of(pp.id);
        if (pts.empty()) bad(pp.id + " is not at any key point. Add it to the \"joins\" of the point where it is attached.");
        else if (pp.kind == "tubes" && pts.size() < 2) bad(pp.id + " is made of tubes but touches only one key point (" + pts[0]->name +
                                                          "). Add key points for the ends and corners of its tubes.");
        else if (pp.kind == "belt" && pts.size() < 2) bad(pp.id + " runs around two discs, so it needs to be in two key points.");
        else if (pts.size() > 1) {
            bool spread = false;
            for (const Point* p : pts) spread |= std::hypot(p->x - pts[0]->x, p->y - pts[0]->y) > plan.size() * 0.01f;
            if (!spread && (pp.kind == "tubes" || pp.kind == "belt"))
                bad("all key points of " + pp.id + " are at the same place. Give each its own x and y.");
        }
    }
    // each part where the breakdown said it is? (tubes span the object, so only their points can tell)
    for (const auto& pp : plan.parts) {
        const auto pts = plan.of(pp.id);
        float x, y;
        if (pp.kind == "tubes" || pp.kind == "belt" || pts.empty() || !plan.rough(pp, x, y)) continue;
        const float dx = std::max(plan.length * 0.22f, 60.f), dy = std::max(plan.height * 0.15f, 40.f);
        auto off = [&](const Point* p) { return std::max(std::abs(p->x - x) / dx, std::abs(p->y - y) / dy); };
        const Point* near = *std::min_element(pts.begin(), pts.end(), [&](const Point* a, const Point* b) { return off(a) < off(b); });
        if (off(near) > 1)
            bad(pp.id + fmt(" should be near (%.0f, %.0f), but its key point ", x, y) + near->name + fmt(" is at (%.0f, %.0f).", near->x, near->y));
    }
    // connected?
    if (!plan.parts.empty()) {
        std::set<std::string> reached{plan.parts[0].id};
        for (size_t pass = 0; pass < plan.parts.size(); ++pass)
            for (const auto& p : plan.points)
                if (std::any_of(p.joins.begin(), p.joins.end(), [&](const std::string& j) { return reached.count(j); }))
                    reached.insert(p.joins.begin(), p.joins.end());
        std::string loose;
        for (const auto& pp : plan.parts)
            if (!reached.count(pp.id) && !plan.of(pp.id).empty()) loose += (loose.empty() ? "" : ", ") + pp.id;
        if (!loose.empty()) bad(loose + " are not connected to " + plan.parts[0].id + ". Two parts are connected when they share a key point.");
    }
    // wheels that stand on the ground must not overlap: y of the axle is the radius
    std::vector<std::pair<const Point*, std::string>> wheels;
    for (const auto& p : plan.points)
        for (const auto& j : p.joins)
            if (plan.part(j)->kind == "wheel") wheels.push_back({&p, j});
    for (size_t i = 0; i < wheels.size(); ++i)
        for (size_t j = i + 1; j < wheels.size(); ++j) {
            const Point *a = wheels[i].first, *b = wheels[j].first;
            if (a == b) {
                bad(wheels[i].second + " and " + wheels[j].second + " are at the same key point (" + a->name + "). Give each wheel its own axle.");
                continue;
            }
            const float gap = std::hypot(a->x - b->x, a->y - b->y);
            if (gap < a->y + b->y)
                bad("the wheels at " + a->name + " and " + b->name + fmt(" overlap: the axles are %.0f mm apart, but the radii add up to %.0f mm.", gap, a->y + b->y) +
                    fmt(" Move them at least %.0f mm apart, or lower both axles.", (a->y + b->y) * 1.1f));
        }
    float lo = 1e9f, hi = -1e9f, ylo = 1e9f, yhi = -1e9f;
    for (const auto& p : plan.points) lo = std::min(lo, p.x), hi = std::max(hi, p.x), ylo = std::min(ylo, p.y), yhi = std::max(yhi, p.y);
    if (!plan.points.empty()) {
        if (hi - lo > plan.length * 1.25f)
            bad(fmt("the key points span %.0f mm, but the object is %.0f mm long. Correct the x values.", hi - lo, plan.length));
        if (hi - lo < plan.length * 0.4f && plan.length > plan.height * 0.7f)
            bad(fmt("the key points only cover x = %.0f to %.0f of an object %.0f mm long. Spread them from the rear to the front.", lo, hi, plan.length));
        if (yhi > plan.height * 1.25f)
            bad(fmt("a key point is %.0f mm high, but the object is only %.0f mm high. Correct the y values.", yhi, plan.height));
        float glo = 1e9f, ghi = -1e9f;  // where it touches the ground
        bool wide = false;              // ... with a flat foot
        for (const auto& p : plan.points)
            for (const auto& j : p.joins) {
                const std::string& kind = plan.part(j)->kind;
                if (kind == "wheel" || p.y < std::max(plan.height * 0.06f, 5.f)) glo = std::min(glo, p.x), ghi = std::max(ghi, p.x), wide |= kind == "block" || kind == "turned";
            }
        if (glo <= ghi && !wide && ghi - glo < plan.length * 0.3f)
            bad(fmt("it would tip over: it touches the ground only between x = %.0f and %.0f. Add a foot or leg point at y = 0 further to the ", glo, ghi) +
                std::string((glo + ghi) / 2 < plan.length / 2 ? "front (larger x)." : "rear (smaller x)."));
        bool stands = ylo < std::max(plan.height * 0.06f, 5.f);
        for (const auto& [p, id] : wheels) stands |= p->y > 0;
        if (!stands) bad(fmt("nothing stands on the ground: the lowest key point is at y = %.0f. Add the points where the object touches the ground (y = 0).", ylo));
        if (ylo < 0) bad("a key point is below the ground (y < 0).");
        if (yhi - ylo < plan.height * 0.25f && plan.height > plan.length * 0.3f)
            bad(fmt("the key points only cover heights %.0f to %.0f mm of an object %.0f mm high. Spread them from the ground to the top.", ylo, yhi, plan.height));
    }
    out.ok = out.problems.empty();
    if (!out.ok) {
        out.feedback = "The key points have problems. Fix them and return the whole corrected JSON:";
        for (size_t i = 0; i < out.problems.size() && i < 6; ++i) out.feedback += "\n- " + out.problems[i];
    }
    out.points = "[";
    for (const auto& p : plan.points) {
        out.points += (out.points.size() > 1 ? "," : "") + std::string("{\"name\":\"") + p.name + "\"" + fmt(",\"x\":%.0f,\"y\":%.0f,\"joins\":[", p.x, p.y);
        for (size_t i = 0; i < p.joins.size(); ++i) out.points += (i ? ",\"" : "\"") + p.joins[i] + "\"";
        out.points += "]}";
    }
    out.points += "]";
    // preview: a ball per key point, thin lines along each part
    if (plan.points.size() >= 2) {
        const float s = plan.size();
        for (const auto& pp : plan.parts) {
            const auto pts = plan.of(pp.id);
            Piece piece;
            const auto color = color_of(pp.color);
            for (size_t i = 0; i < pts.size(); ++i) {
                piece.scene.parts.push_back(prim(Shape::Sphere, {s * 0.028f, 0, 0}, {pts[i]->x, pts[i]->y, 0}, {1.f, 0.42f, 0.12f}));
                if (i && std::hypot(pts[i]->x - pts[i - 1]->x, pts[i]->y - pts[i - 1]->y) > 1)
                    piece.scene.parts.push_back(rod({pts[i - 1]->x, pts[i - 1]->y, 0}, {pts[i]->x, pts[i]->y, 0}, s * 0.009f, color));
            }
            if (!piece.scene.parts.empty()) append(out.preview, out.colors, mesh_scene(piece.scene, 120), piece);
        }
    }
    return out;
}

std::string plan_text(const std::string& plan_json) {
    const Plan plan = parse_plan(plan_json);
    std::string s = "Object: " + plan.object + fmt(", %.0f long, %.0f high, %.0f wide.\nParts:", plan.length, plan.height, plan.width);
    for (const auto& p : plan.parts) {
        s += "\n- " + p.id + " (" + p.kind + "): " + p.what;
        if (p.size[0] > 0) s += fmt("; %.0f long, %.0f high", p.size[0], p.size[1]);
        float x, y;
        if (plan.rough(p, x, y)) s += fmt("; around x %.0f, y %.0f", x, y);
    }
    return s;
}

std::string part_brief(const std::string& plan_json, const std::string& specs_json, const std::string& id) {
    const Plan plan = parse_plan(plan_json);
    const PartPlan* pp = plan.part(id);
    if (!pp) return "";
    std::map<std::string, std::string> ignored;
    const auto built = make_all(plan, specs_json, ignored);
    std::string s = "Object: " + plan.object + fmt(", %.0f long, %.0f high, %.0f wide.\n", plan.length, plan.height, plan.width);
    s += "Part to make: " + pp->id + " (" + pp->kind + "): " + pp->what + (pp->above >= 0 ? fmt(", its middle about %.0f mm above the ground", pp->above) : "") +
         (pp->size[0] > 0 ? fmt("; planned size %.0f long, %.0f high, %.0f wide", pp->size[0], pp->size[1], pp->size[2]) : "") + "\nIts key points (side view, x to the front, y up):\n";
    const auto pts = plan.of(id);
    std::set<std::string> near;
    for (const Point* p : pts) {
        s += "- " + p->name + fmt(" (%.0f, %.0f)", p->x, p->y);
        std::string others;
        for (const auto& j : p->joins)
            if (j != id) others += (others.empty() ? "" : ", ") + j, near.insert(j);
        if (!others.empty()) s += ", joined to " + others;
        s += "\n";
        if (pp->kind == "wheel") s += fmt("  the axle is %.0f mm above the ground, so a wheel standing on the ground has diameter %.0f\n", p->y, 2 * p->y);
    }
    if (pp->kind == "tubes" && pts.size() > 1) {
        s += "Distances:";
        int n = 0;
        for (size_t i = 0; i < pts.size(); ++i)
            for (size_t j = i + 1; j < pts.size() && n < 10; ++j, ++n)
                s += (n ? ", " : " ") + pts[i]->name + " to " + pts[j]->name + fmt(" %.0f", std::hypot(pts[i]->x - pts[j]->x, pts[i]->y - pts[j]->y));
        s += "\n";
    }
    for (const auto& o : near) {
        const auto it = built.find(o);
        const PartPlan* op = plan.part(o);
        if (it == built.end()) {
            s += "Neighbour " + o + " (" + op->kind + "): " + op->what + "\n";
            continue;
        }
        const Built& b = it->second;
        if (op->kind == "wheel") {
            s += "Neighbour " + o + fmt(": a wheel %.0f mm in diameter and %.0f mm wide", 2 * b.radius, 2 * b.half_width);
            if (b.centre_z > 0.5f) s += fmt(", one on each side, %.0f mm from the middle", b.centre_z);
            else if (pp->kind == "tubes") s += ". It is in the middle, so tubes that reach its axle must be a pair, one on each side";
            s += "\n";
        } else if (op->kind == "disc") {
            s += "Neighbour " + o + fmt(": a disc %.0f mm in diameter\n", 2 * b.radius);
        } else {
            Vec3 lo{1e9f, 1e9f, 1e9f}, hi{-1e9f, -1e9f, -1e9f};
            for (const auto& piece : b.pieces) {
                Vec3 a, c;
                csg::tight_bounds(piece.scene, a, c);
                for (int d = 0; d < 3; ++d) lo[d] = std::min(lo[d], a[d] + piece.at[d]), hi[d] = std::max(hi[d], c[d] + piece.at[d]);
            }
            s += "Neighbour " + o + " (" + op->kind + fmt("): %.0f mm long, %.0f high, %.0f wide\n", hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
        }
    }
    return s;
}

PlanBuild build_plan(const std::string& plan_json, const std::string& specs_json, int resolution) {
    const auto t0 = std::chrono::steady_clock::now();
    PlanBuild out;
    const Plan plan = parse_plan(plan_json);
    auto all = make_all(plan, specs_json, out.problems);
    fit_axles(plan, all, out.notes);
    auto complain = [&](const std::string& id, const std::string& s) { out.problems[id] += (out.problems[id].empty() ? "" : "; ") + s; };

    // Surface points for the checks come from a coarse mesh; the shapes themselves are exact distances.
    std::map<std::string, std::vector<Vec3>> samples;
    out.lo = {1e9f, 1e9f, 1e9f}, out.hi = {-1e9f, -1e9f, -1e9f};
    for (const auto& pp : plan.parts) {
        PlanPart part;
        part.id = pp.id;
        auto it = all.find(pp.id);
        if (it != all.end()) {
            const auto& pieces = it->second.pieces;
            const int n = resolution > 0 ? resolution : 64;
            Mesh local;
            for (size_t i = 0; i < pieces.size(); ++i) {
                // left/right copies share a mesh, unless their fitted axles differ
                const bool same = i > 0 && pieces[i].scene.parts.back().at == pieces[i - 1].scene.parts.back().at;
                if (!same) local = mesh_scene(pieces[i].scene, n);
                append(part.mesh, part.colors, local, pieces[i]);
            }
            part.built = !part.mesh.vertices.empty();
            part.lo = {1e9f, 1e9f, 1e9f}, part.hi = {-1e9f, -1e9f, -1e9f};
            grow(part.lo, part.hi, part.mesh.vertices);
            grow(out.lo, out.hi, part.mesh.vertices);
            auto& s = samples[pp.id];
            const size_t step = std::max<size_t>(part.mesh.vertices.size() / 5000, 1);
            for (size_t v = 0; v < part.mesh.vertices.size(); v += step) s.push_back(part.mesh.vertices[v]);
        }
        out.parts.push_back(std::move(part));
    }
    if (all.empty()) return out;

    const float touch = std::max(4.f, plan.size() * 0.006f);
    auto gap = [&](const std::string& a, const std::string& b) {  // smallest distance between two parts
        float d = 1e9f;
        for (const Vec3& v : samples[a]) d = std::min(d, all[b].distance(v));
        for (const Vec3& v : samples[b]) d = std::min(d, all[a].distance(v));
        return d;
    };

    for (const auto& [id, b] : all)
        if (b.plan->kind == "wheel")
            for (const auto& piece : b.pieces)
                if (piece.at[1] - b.radius < -touch) {
                    complain(id, fmt("it sinks %.0f mm into the ground: its axle is %.0f mm high, so its diameter is at most %.0f", b.radius - piece.at[1], piece.at[1], 2 * piece.at[1]));
                    break;
                }

    // Sizes against the breakdown. Tubes follow the key points, wheels the ground: those are checked elsewhere.
    for (const auto& q : out.parts) {
        const PartPlan& pp = *plan.part(q.id);
        if (!q.built || (pp.kind != "block" && pp.kind != "turned" && pp.kind != "bent_bar")) continue;
        static const char* kName[3] = {"long", "high", "wide"};
        std::string s;
        for (int d = 0; d < 3; ++d) {
            const float is = q.hi[d] - q.lo[d], want = pp.size[d];
            if (want < 1 || (d == 2 && all[q.id].centre_z > 0.5f)) continue;  // a pair spans the object
            if (std::abs(is - want) > std::max(want * 0.6f, 30.f)) s += (s.empty() ? "" : " and ") + fmt("%.0f mm ", is) + kName[d] + fmt(" instead of %.0f", want);
        }
        if (!s.empty()) complain(q.id, "it is " + s);
    }

    // Joints: every part listed at a key point must touch another part listed there.
    std::set<std::string> open;
    for (const auto& p : plan.points) {
        std::vector<std::string> here;
        for (const auto& j : p.joins)
            if (all.count(j)) here.push_back(j);
        if (here.size() < 2) continue;
        for (const auto& a : here) {
            ++out.joints;
            float best = 1e9f;
            std::string with;
            for (const auto& b : here)
                if (a != b)
                    if (const float d = gap(a, b); d < best) best = d, with = b;
            if (best <= touch) continue;
            ++out.open_joints;
            const std::string kind = plan.part(a)->kind;
            if (!open.insert(a).second) continue;
            std::string s = fmt("there is a gap of %.0f mm to ", best) + with + " at " + p.name + fmt(" (%.0f, %.0f)", p.x, p.y) + ". ";
            if (kind == "tubes") s += "Add a tube that ends at " + p.name + ".";
            else if (kind == "block") s += "Make it larger, choose another \"anchor\", so that it touches.";
            else s += "Place it at " + p.name + " or make it larger.";
            complain(a, s);
        }
    }

    // Collisions: parts that share no key point may not overlap; a wheel, disc or belt has to turn freely,
    // so there nothing may cut through it except close to its axle.
    std::vector<std::string> ids;
    for (const auto& pp : plan.parts)
        if (all.count(pp.id)) ids.push_back(pp.id);
    for (size_t i = 0; i < ids.size(); ++i)
        for (size_t j = i + 1; j < ids.size(); ++j) {
            const Built &A = all[ids[i]], &B = all[ids[j]];
            std::vector<const Point*> shared;
            for (const auto& p : plan.points)
                if (p.has(ids[i]) && p.has(ids[j])) shared.push_back(&p);
            const bool ta = on_axle(A.plan->kind), tb = on_axle(B.plan->kind);
            if (!shared.empty() && !(ta != tb)) continue;  // welded together, or running on the same axle
            const Built& turning = ta ? A : B;
            const float keep = shared.empty() ? 0 : std::max(turning.radius * 0.35f, 25.f);
            float deepest = 0;
            Vec3 at{};
            int count = 0;
            auto scan = [&](const std::string& from, const Built& in) {
                for (const Vec3& v : samples[from]) {
                    bool free = false;
                    for (const Point* p : shared) free |= std::hypot(v[0] - p->x, v[1] - p->y) < keep;
                    if (free) continue;
                    const float d = in.distance(v);
                    if (d < -touch * 0.6f) ++count;
                    if (d < deepest) deepest = d, at = v;
                }
            };
            scan(ids[i], B), scan(ids[j], A);
            if (count < 4 || deepest > -touch * 0.6f) continue;
            ++out.collisions;
            const std::string pos = fmt(" near (%.0f, %.0f)", at[0], at[1]);
            const bool fixed_is_a = tb && !ta;
            if (ta != tb) {
                const Built& still = fixed_is_a ? A : B;
                const Built& turns = fixed_is_a ? B : A;
                std::string s = "it cuts through " + turns.plan->id + pos + ". ";
                if (still.plan->kind == "tubes") s += "A tube that passes it must have \"pair\": true, or take another way.";
                else s += "Make it smaller or move it out of the way.";
                complain(still.plan->id, s);
            } else {
                // blame the part that is easier to change: a block before a frame
                const bool a_first = A.plan->kind != "tubes";
                complain(a_first ? ids[i] : ids[j], "it runs into " + (a_first ? ids[j] : ids[i]) + pos + ", which it is not attached to. Make it smaller or move it.");
            }
        }

    // measured summary
    out.facts = plan.object + fmt(": %.0f mm long, %.0f high, %.0f wide (planned", out.hi[0] - out.lo[0], out.hi[1] - out.lo[1], out.hi[2] - out.lo[2]) +
                fmt(" %.0f x %.0f x %.0f).\n", plan.length, plan.height, plan.width);
    for (const auto& p : out.parts)
        if (p.built)
            out.facts += "- " + p.id + fmt(": %.0f long, %.0f high, %.0f wide", p.hi[0] - p.lo[0], p.hi[1] - p.lo[1], p.hi[2] - p.lo[2]) +
                         fmt(", from %.0f to %.0f mm above the ground\n", p.lo[1], p.hi[1]);
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

}  // namespace vibecad::plan
