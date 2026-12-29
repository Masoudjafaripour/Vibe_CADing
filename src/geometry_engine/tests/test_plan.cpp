// Planned assemblies: each check must catch the mistake it is there for, and accept a sound plan.
#include <cstdio>
#include <string>

#include "vibecad/plan.hpp"

using namespace vibecad;

static int failed = 0;
#define CHECK(x) \
    do { \
        if (!(x)) std::printf("FAILED line %d: %s\n", __LINE__, #x), ++failed; \
    } while (0)

static bool has(const std::string& s, const char* w) { return s.find(w) != std::string::npos; }
static void replace(std::string& s, const std::string& a, const std::string& b) {
    const size_t i = s.find(a);
    CHECK(i != std::string::npos);
    if (i != std::string::npos) s.replace(i, a.size(), b);
}

// A two-wheeled cart: one wheel in front, one at the back, a frame between them and a seat on top.
static const std::string kParts = R"("object":"cart","length":1600,"height":800,"width":500,"parts":[
 {"id":"frame","kind":"tubes","color":"red","what":"frame","position":"middle","above_ground":400,"long":1000,"high":600,"wide":100},
 {"id":"front_wheel","kind":"wheel","color":"steel","what":"wheel","position":"front","above_ground":300,"long":600,"high":600,"wide":40},
 {"id":"rear_wheel","kind":"wheel","color":"steel","what":"wheel","position":"rear","above_ground":300,"long":600,"high":600,"wide":40},
 {"id":"seat","kind":"block","color":"black","what":"seat","position":"middle","above_ground":700,"long":300,"high":40,"wide":200}])";
static const std::string kPoints = R"(,"points":[
 {"name":"rear_axle","x":300,"y":300,"joins":["rear_wheel","frame"]},
 {"name":"front_axle","x":1300,"y":300,"joins":["front_wheel","frame"]},
 {"name":"top","x":800,"y":700,"joins":["frame","seat"]}]})";
static const std::string kPlan = "{" + kParts + kPoints;
static const std::string kSpecs = R"({
 "frame":{"tubes":[{"from":"rear_axle","to":"top","diameter":30,"pair":true},{"from":"front_axle","to":"top","diameter":30,"pair":true}]},
 "front_wheel":{"at":["front_axle"],"diameter":600,"width":40,"spokes":24,"pair":false},
 "rear_wheel":{"at":["rear_axle"],"diameter":600,"width":40,"spokes":24,"pair":false},
 "seat":{"at":["top"],"anchor":"bottom","length":300,"height":40,"width":200,"round":5,"tilt":0,"hollow":false,"pair":false}})";

int main() {
    // a sound plan passes every step
    CHECK(plan::check_breakdown("{" + kParts + "}").empty());
    const plan::PlanCheck ok = plan::check_plan(kPlan);
    CHECK(ok.ok && ok.feedback.empty() && !ok.preview.triangles.empty());
    const plan::PlanBuild b = plan::build_plan(kPlan, kSpecs, 80);
    CHECK(b.parts.size() == 4 && b.problems.empty() && b.open_joints == 0 && b.collisions == 0);
    for (const auto& p : b.parts) CHECK(p.built && p.colors.size() == p.mesh.vertices.size() && analyze(p.mesh).watertight);
    CHECK(b.lo[1] > -5 && b.lo[1] < 5);  // it stands on the ground
    const float wide = b.parts[0].hi[2] - b.parts[0].lo[2];
    CHECK(wide > 40 + 2 * 30 && wide < 200);  // the frame straddles the wheel, and stays close to it

    // breakdown: contradictions
    std::string p = "{" + kParts + "}";
    replace(p, "\"height\":800", "\"height\":2000");
    CHECK(has(plan::check_breakdown(p), "highest part"));
    p = "{" + kParts + "}";
    replace(p, "\"long\":300,\"high\":40", "\"long\":300,\"high\":300");
    CHECK(has(plan::check_breakdown(p), "flat part"));

    // key points
    p = kPlan, replace(p, R"("joins":["frame","seat"])", R"("joins":["frame"])");
    CHECK(has(plan::check_plan(p).feedback, "seat is not at any key point"));
    p = kPlan, replace(p, "\"x\":1300", "\"x\":700");
    CHECK(has(plan::check_plan(p).feedback, "overlap"));
    p = kPlan, replace(p, R"("joins":["rear_wheel","frame"])", R"("joins":["rear_wheel"])");
    CHECK(has(plan::check_plan(p).feedback, "not connected"));
    p = kPlan, replace(p, "\"x\":300", "\"x\":1301"), replace(p, "\"x\":1300", "\"x\":300"), replace(p, "\"x\":1301", "\"x\":1300");
    const plan::PlanCheck flipped = plan::check_plan(p);  // back to front: the engine turns it round
    CHECK(flipped.ok && !flipped.notes.empty());

    // parts
    std::string s = kSpecs;
    replace(s, R"(,{"from":"front_axle","to":"top","diameter":30,"pair":true})", "");
    plan::PlanBuild r = plan::build_plan(kPlan, s, 0);
    CHECK(r.open_joints > 0 && has(r.problems["frame"], "gap"));
    s = kSpecs, replace(s, "\"diameter\":600", "\"diameter\":800");
    CHECK(has(plan::build_plan(kPlan, s, 0).problems["front_wheel"], "into the ground"));
    s = kSpecs, replace(s, "\"pair\":true", "\"pair\":false"), replace(s, "\"pair\":true", "\"pair\":false");
    r = plan::build_plan(kPlan, s, 0);
    CHECK(r.collisions > 0 && has(r.problems["frame"], "cuts through"));
    s = kSpecs, replace(s, "\"height\":40", "\"height\":400");
    CHECK(has(plan::build_plan(kPlan, s, 0).problems["seat"], "instead of 40"));

    // what the model is told, and answers no engine should crash on
    CHECK(has(plan::plan_text(kPlan), "around x 1300, y 300"));
    CHECK(has(plan::part_brief(kPlan, kSpecs, "frame"), "must be a pair"));
    CHECK(plan::part_brief(kPlan, kSpecs, "nothing").empty());
    CHECK(!plan::check_plan("{\"parts\":").ok);
    CHECK(plan::build_plan(kPlan, "{}", 0).parts.size() == 4);
    CHECK(has(plan::build_plan(kPlan, R"({"seat":{"at":["nowhere"]},"frame":{"tubes":[]}})", 0).problems["seat"], "no key point"));

    if (!failed) std::printf("plan: all checks passed\n");
    return failed != 0;
}
