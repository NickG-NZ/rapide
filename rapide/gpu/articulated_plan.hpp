#pragma once
#include "rapide/gpu/articulated.hpp"
#include "rapide/gpu/packing.hpp"

namespace rapide::gpu::detail::articulated {

// Seed the traversal with every static mount. Each remaining component
// receives one floating root. Every edge must discover exactly one child.
inline std::vector<Node> plan(const Model &model) {
  model.validate();
  const int count = static_cast<int>(model.bodies.size());
  std::vector<Node> nodes(count);
  std::vector<std::vector<const Joint *>> edges(count);
  for (const auto &j : model.joints) {
    if (j.type != JointType::Fixed && j.type != JointType::Revolute &&
        j.type != JointType::Prismatic) {
      throw std::invalid_argument(
          "CUDA ABA supports fixed, revolute and prismatic joints");
    }
    edges[j.a].push_back(&j);
    edges[j.b].push_back(&j);
  }
  std::vector<bool> seen(count);
  int head = 0, tail = 0;
  const auto enqueue = [&](int body) {
    seen[body] = true;
    nodes[tail++].order = body;
  };
  for (int i = 0; i < count; ++i) {
    if (!model.bodies[i].dynamic()) {
      enqueue(i);
    }
  }
  std::size_t used = 0;
  for (int root = 0; root < count; ++root) {
    if (!seen[root]) {
      enqueue(root);
      nodes[root].kind = Kind::Floating;
    }
    while (head < tail) {
      const int parent = nodes[head++].order;
      for (const auto *j : edges[parent]) {
        const int child = j->a == parent ? j->b : j->a;
        if (seen[child]) {
          continue;
        }
        auto &node = nodes[child];
        node.parent = parent;
        node.sibling = nodes[parent].child;
        nodes[parent].child = child;
        node.depth = nodes[parent].depth + 1;
        node.kind = j->type == JointType::Fixed      ? Kind::Fixed
                    : j->type == JointType::Revolute ? Kind::Hinge
                                                     : Kind::Slider;
        node.joint = pack_joint(model, *j);
        node.joint_id = static_cast<int>(j - model.joints.data());
        enqueue(child);
        ++used;
      }
    }
  }
  if (used != model.joints.size()) {
    throw std::invalid_argument(
        "CUDA ABA requires a forest with at most one mount per component");
  }
  int dofs = 0;
  for (int i = 0; i < count; ++i) {
    nodes[i].com = pack_vector(model.bodies[i].com);
  }
  for (auto &node : nodes) {
    node.dof = dofs;
    dofs += node.width();
    node.chain_start = node.kind == Kind::Static || node.child < 0 ||
                       nodes[node.child].sibling >= 0;
  }
  return nodes;
}

// Pack independent chains by the number of forks above them. The GPU
// can process an entire level at once, working from the leaves inward.
inline std::vector<int> chain_levels(std::vector<Node> &nodes) {
  std::vector<int> level(nodes.size());
  std::vector<std::vector<int>> groups;
  for (int k = 0; k < int(nodes.size()); ++k) {
    int i = nodes[k].order;
    int parent = nodes[i].parent;
    if (parent >= 0) {
      level[i] = level[parent] + int(nodes[parent].chain_start &&
                                     nodes[parent].kind != Kind::Static);
    }
    if (nodes[i].chain_start) {
      if (level[i] >= int(groups.size())) {
        groups.resize(level[i] + 1);
      }
      groups[level[i]].push_back(i);
    }
  }
  std::vector<int> offsets{0};
  int cursor = 0;
  for (const auto &group : groups) {
    for (int i : group) {
      nodes[cursor++].chain = i;
    }
    offsets.push_back(cursor);
  }
  return offsets;
}
} // namespace rapide::gpu::detail::articulated
