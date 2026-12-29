// Planned assemblies: an LLM breaks an object ("a road bike") into parts and key points, then
// writes each part. This module never designs anything. It checks the plan, tells the model what
// each part has to connect to, builds the shapes and reports what does not fit:
//
//   breakdown -> check_breakdown() -> key points -> check_plan() -> part_brief() per part -> build_plan() -> feedback
//
// Units are millimetres in real-life size. The key points live in the side view: x along the
// object, y up from the ground; z is left/right, with the object symmetric about z = 0.
// Pipeline, prompts and evaluation: src/planner/README.md.
#pragma once
#include <map>
#include <string>
#include <vector>

#include "vibecad/mesh.hpp"

namespace vibecad::plan {

// Does the breakdown agree with itself (heights, ground, wheels, belts)? Feedback for the LLM; empty when it does.
std::string check_breakdown(const std::string& plan_json);

struct PlanCheck {
    bool ok = false;
    std::vector<std::string> problems;
    std::vector<std::string> notes;  // what was normalised (front/back flipped, ...)
    std::string feedback;            // for the LLM; empty when the plan holds up
    std::string points;              // the "points" array, normalised, as JSON
    Mesh preview;                    // the skeleton: key points and the lines between them
    std::vector<Vec3> colors;
};

// plan: {"object", "length", "height", "width", "parts": [{id, kind, color, what, position, above_ground, long, high, wide}], "points": [{name, x, y, joins}]}
PlanCheck check_plan(const std::string& plan_json);

// The breakdown as text for the LLM, with each part's position in words turned into a rough x, y.
std::string plan_text(const std::string& plan_json);

// What one part must respect, as text for the LLM: its key points, the distances between them,
// its neighbours (with their sizes, once built) and the room it has.
std::string part_brief(const std::string& plan_json, const std::string& specs_json, const std::string& id);

struct PlanPart {
    std::string id;
    Mesh mesh;                 // in place, world coordinates
    std::vector<Vec3> colors;  // per vertex, 0-1
    bool built = false;
    Vec3 lo{}, hi{};           // bounding box
};

struct PlanBuild {
    std::vector<PlanPart> parts;
    std::map<std::string, std::string> problems;  // part id -> what to change (for the LLM)
    std::vector<std::string> notes;               // adjustments made by the engine (axles fitted, ...)
    std::string facts;                            // measured summary, for a judge
    int joints = 0, open_joints = 0, collisions = 0;
    Vec3 lo{}, hi{};
    double ms = 0;
};

// specs: {part id: part JSON}. resolution 0 checks without meshing.
PlanBuild build_plan(const std::string& plan_json, const std::string& specs_json, int resolution = 120);

}  // namespace vibecad::plan
