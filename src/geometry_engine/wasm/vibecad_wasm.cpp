// WebAssembly entry points for the website's live text-to-CAD demo. Same
// engine as the Python module: part spec -> mesh -> printability -> feedback.
// Build: ./build.sh  (Emscripten)
#include <emscripten/bind.h>
#include <emscripten/val.h>

#include "vibecad/csg.hpp"
#include "vibecad/assembly.hpp"
#include "vibecad/families.hpp"
#include "vibecad/plan.hpp"

using namespace emscripten;
using namespace vibecad;

namespace {

csg::BuildResult last;  // kept so stl() can export the last part without rebuilding

template <class T>
val copy_array(const char* type, const T* data, size_t n) {
    return val::global(type).new_(val(typed_memory_view(n, data)));
}

val strings(const std::vector<std::string>& v) {
    val out = val::array();
    for (const auto& s : v) out.call<void>("push", s);
    return out;
}

val build(const std::string& spec, int resolution, float min_wall, int target_triangles) {
    csg::BuildOptions o;
    o.resolution = resolution, o.min_wall = min_wall, o.target_triangles = size_t(std::max(target_triangles, 0));
    last = csg::build(spec, o);
    const csg::BuildResult& r = last;
    val out = val::object();
    out.set("ok", r.ok);
    out.set("name", r.name);
    out.set("verdict", r.verdict);
    out.set("feedback", r.feedback);
    out.set("expanded", r.expanded);
    out.set("errors", strings(r.errors));
    out.set("warnings", strings(r.warnings));
    out.set("notes", strings(r.notes));
    if (r.ok) {
        out.set("positions", copy_array("Float32Array", reinterpret_cast<const float*>(r.mesh.vertices.data()), r.mesh.vertices.size() * 3));
        out.set("indices", copy_array("Uint32Array", reinterpret_cast<const uint32_t*>(r.mesh.triangles.data()), r.mesh.triangles.size() * 3));
        out.set("colors", copy_array("Float32Array", reinterpret_cast<const float*>(r.colors.data()), r.colors.size() * 3));
    }
    out.set("triangles", double(r.mesh.triangles.size()));
    out.set("watertight", r.stats.watertight);
    out.set("shells", double(r.stats.components));
    out.set("genus", double(r.stats.genus));
    out.set("volume", r.stats.volume);
    val size = val::array();
    for (float s : r.print.size_mm) size.call<void>("push", s);
    out.set("size", size);
    out.set("overhang", r.print.overhang_fraction);
    out.set("thin", r.thickness.thin_volume_fraction);
    val ms = val::object();
    ms.set("sample", r.ms_sample), ms.set("mesh", r.ms_mesh), ms.set("check", r.ms_check);
    out.set("ms", ms);
    return out;
}

// Binary STL of the last built part (Z up, mm), as a Uint8Array.
val stl() {
    const std::vector<char> bytes = csg::stl_bytes(last.mesh);
    return copy_array("Uint8Array", reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
}

csg::AssemblyResult last_assembly;

// Parts ({id: spec}) + mates -> placed parts, collisions, merged mesh and feedback.
val assemble(const std::string& parts, const std::string& mates, int resolution) {
    csg::AssemblyOptions o;
    o.resolution = resolution;
    last_assembly = csg::assemble(parts, mates, o);
    const csg::AssemblyResult& r = last_assembly;
    val out = val::object();
    out.set("ok", r.ok);
    out.set("name", r.name);
    out.set("feedback", r.feedback);
    out.set("errors", strings(r.errors));
    out.set("notes", strings(r.notes));
    if (!r.mesh.triangles.empty()) {
        out.set("positions", copy_array("Float32Array", reinterpret_cast<const float*>(r.mesh.vertices.data()), r.mesh.vertices.size() * 3));
        out.set("indices", copy_array("Uint32Array", reinterpret_cast<const uint32_t*>(r.mesh.triangles.data()), r.mesh.triangles.size() * 3));
        out.set("colors", copy_array("Float32Array", reinterpret_cast<const float*>(r.colors.data()), r.colors.size() * 3));
    }
    val placed = val::array();
    for (const auto& p : r.placed) {
        val o2 = val::object();
        o2.set("id", p.id), o2.set("of", p.of), o2.set("name", p.name);
        placed.call<void>("push", o2);
    }
    out.set("placed", placed);
    out.set("overlaps", double(r.overlaps.size()));
    out.set("triangles", double(r.mesh.triangles.size()));
    out.set("ms", r.ms);
    return out;
}

// Port names of a part; empty if the spec does not build.
val part_ports(const std::string& spec) {
    std::vector<std::string> names;
    try {
        for (const auto& p : csg::part_ports(csg::scene_of(spec))) names.push_back(p.name);
    } catch (const csg::SpecError&) {
    }
    return strings(names);
}

// v2 prompts: the families a request is about, and the guide for just those.
val select_families(const std::string& text, int k, const std::string& always) {
    return strings(csg::select_families(text, k, always));
}
std::string families_guide(const std::string& comma_separated) {
    std::vector<std::string> names;
    size_t start = 0;
    while (start <= comma_separated.size()) {
        const size_t end = comma_separated.find(',', start);
        const std::string n = comma_separated.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (!n.empty()) names.push_back(n);
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return csg::families_guide(names);
}

val assembly_stl() {
    const std::vector<char> bytes = csg::stl_bytes(last_assembly.mesh);
    return copy_array("Uint8Array", reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
}

// ---- planned assemblies (src/planner) ----

void set_mesh(val& out, const Mesh& mesh, const std::vector<Vec3>& colors) {
    out.set("positions", copy_array("Float32Array", reinterpret_cast<const float*>(mesh.vertices.data()), mesh.vertices.size() * 3));
    out.set("indices", copy_array("Uint32Array", reinterpret_cast<const uint32_t*>(mesh.triangles.data()), mesh.triangles.size() * 3));
    out.set("colors", copy_array("Float32Array", reinterpret_cast<const float*>(colors.data()), colors.size() * 3));
}

val check_plan(const std::string& text) {
    const plan::PlanCheck r = plan::check_plan(text);
    val out = val::object();
    out.set("ok", r.ok);
    out.set("problems", strings(r.problems));
    out.set("notes", strings(r.notes));
    out.set("feedback", r.feedback);
    out.set("points", r.points);
    set_mesh(out, r.preview, r.colors);
    return out;
}

Mesh last_plan;

// resolution 0 only checks: no mesh is returned.
val build_plan(const std::string& text, const std::string& specs, int resolution) {
    const plan::PlanBuild r = plan::build_plan(text, specs, resolution);
    val out = val::object(), parts = val::array(), problems = val::object();
    Mesh all;
    std::vector<Vec3> colors;
    for (const auto& p : r.parts) {
        if (!p.built) continue;
        val o = val::object(), size = val::array();
        for (int d = 0; d < 3; ++d) size.call<void>("push", p.hi[d] - p.lo[d]);
        o.set("id", p.id), o.set("size", size), o.set("triangles", double(p.mesh.triangles.size()));
        parts.call<void>("push", o);
        if (resolution <= 0) continue;
        const uint32_t base = uint32_t(all.vertices.size());
        all.vertices.insert(all.vertices.end(), p.mesh.vertices.begin(), p.mesh.vertices.end());
        colors.insert(colors.end(), p.colors.begin(), p.colors.end());
        for (const auto& t : p.mesh.triangles) all.triangles.push_back({t[0] + base, t[1] + base, t[2] + base});
    }
    for (const auto& [id, text2] : r.problems) problems.set(id, text2);
    out.set("parts", parts);
    out.set("problems", problems);
    out.set("notes", strings(r.notes));
    out.set("facts", r.facts);
    out.set("joints", r.joints), out.set("openJoints", r.open_joints), out.set("collisions", r.collisions);
    out.set("triangles", double(all.triangles.size()));
    out.set("ms", r.ms);
    if (!all.triangles.empty()) {
        set_mesh(out, all, colors);
        last_plan = std::move(all);
    }
    return out;
}

val plan_stl() {
    const std::vector<char> bytes = csg::stl_bytes(last_plan);
    return copy_array("Uint8Array", reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
}

}  // namespace

EMSCRIPTEN_BINDINGS(vibecad) {
    function("assemble", &assemble);
    function("assemblyStl", &assembly_stl);
    function("describeParts", &csg::describe_parts);
    function("partPorts", &part_ports);
    function("selectFamilies", &select_families);
    function("familiesGuide", &families_guide);
    function("assemblyGuide", &csg::assembly_guide);
    function("build", &build);
    function("checkBreakdown", &plan::check_breakdown);
    function("planText", &plan::plan_text);
    function("checkPlan", &check_plan);
    function("partBrief", &plan::part_brief);
    function("buildPlan", &build_plan);
    function("planStl", &plan_stl);
    function("stl", &stl);
    function("specGuide", &csg::spec_guide);
}
