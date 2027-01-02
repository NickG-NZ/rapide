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
  int next_tree = 0;
  std::size_t used = 0;
  for (int root = 0; root < count; ++root) {
    if (!seen[root]) {
      enqueue(root);
      nodes[root].kind = Kind::Floating;
      nodes[root].tree = next_tree++;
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
        node.tree = nodes[parent].kind == Kind::Static ? next_tree++
                                                       : nodes[parent].tree;
        node.kind = j->type == JointType::Fixed      ? Kind::Fixed
                    : j->type == JointType::Revolute ? Kind::Hinge
                                                     : Kind::Slider;
        node.joint = pack_joint(model, *j);
        enqueue(child);
        ++used;
      }
    }
  }
  if (used != model.joints.size()) {
    throw std::invalid_argument(
        "CUDA ABA requires a forest with at most one mount per component");
  }
  std::vector<std::vector<int>> tree_bodies(next_tree);
  for (int k = 0; k < count; ++k) {
    const int body = nodes[k].order;
    if (nodes[body].tree >= 0) {
      tree_bodies[nodes[body].tree].push_back(body);
    }
  }
  int dofs = 0;
  for (int t = 0; t < next_tree; ++t) {
    for (int body : tree_bodies[t]) {
      nodes[body].dof = dofs;
      dofs += nodes[body].width();
    }
  }
  for (auto &node : nodes) {
    node.chain_start = node.kind == Kind::Static || node.child < 0 ||
                       nodes[node.child].sibling >= 0;
  }
  return nodes;
}

struct ForestLayout {
  int dofs = 0;
  int num_trees = 0;
  std::vector<int> dof_node;
  std::vector<int> tree_dof_offset;
  std::vector<int> tree_body_offset;
  std::vector<int> tree_bodies;
};

inline ForestLayout forest_layout(const std::vector<Node> &nodes) {
  ForestLayout layout;
  for (const auto &node : nodes) {
    if (node.tree >= layout.num_trees) {
      layout.num_trees = node.tree + 1;
    }
    if (node.width() > 0) {
      layout.dofs = std::max(layout.dofs, node.dof + node.width());
    }
  }
  layout.dof_node.assign(layout.dofs, -1);
  layout.tree_dof_offset.assign(layout.num_trees + 1, 0);
  layout.tree_body_offset.assign(layout.num_trees + 1, 0);
  for (int i = 0; i < int(nodes.size()); ++i) {
    const auto &node = nodes[i];
    if (node.width() > 0) {
      layout.dof_node[node.dof] = i;
      if (node.tree >= 0) {
        layout.tree_dof_offset[node.tree + 1] += node.width();
      }
    }
    if (node.tree >= 0) {
      layout.tree_body_offset[node.tree + 1] += 1;
    }
  }
  for (int t = 0; t < layout.num_trees; ++t) {
    layout.tree_dof_offset[t + 1] += layout.tree_dof_offset[t];
    layout.tree_body_offset[t + 1] += layout.tree_body_offset[t];
  }
  layout.tree_bodies.assign(layout.tree_body_offset[layout.num_trees], -1);
  std::vector<int> cursor = layout.tree_body_offset;
  for (int i = 0; i < int(nodes.size()); ++i) {
    const int t = nodes[i].tree;
    if (t >= 0) {
      layout.tree_bodies[cursor[t]++] = i;
    }
  }
  return layout;
}

// Pack independent chains by the number of forks above them. The GPU
// can process an entire level at once, working from the leaves inward
// (factor) or from the roots outward (recover).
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
      if (nodes[i].kind != Kind::Static) {
        int cur = i;
        nodes[cur].chain_next = -1;
        for (;;) {
          const int p = nodes[cur].parent;
          if (nodes[cur].kind == Kind::Floating || p < 0 ||
              nodes[p].kind == Kind::Static ||
              nodes[nodes[p].child].sibling >= 0) {
            nodes[i].chain_top = cur;
            break;
          }
          nodes[p].chain_next = cur;
          cur = p;
        }
      }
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
