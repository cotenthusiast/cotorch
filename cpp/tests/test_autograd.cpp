// Gradient tests for cotorch::Tensor. Plain executable, no framework: exits
// non-zero on failure.
//
// How it works: nudge one input number up and down a little, see how much the
// final number moves, and compare that with what backward() says.
#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cotorch/tensor.hpp"

using cotorch::index_t;
using cotorch::Tensor;
using Inputs = std::vector<Tensor>;
using Fn = std::function<Tensor(const Inputs &)>;

static int failures = 0;

// Every output number gets a different weight, so a rule that forgets to use
// the incoming gradient can't pass by luck.
static Tensor weights_for(const Tensor &out) {
  std::vector<float> w(static_cast<std::size_t>(out.numel()));
  for (std::size_t i = 0; i < w.size(); i++) {
    w[i] = 0.5f + 0.75f * static_cast<float>(i % 5);
  }
  return Tensor::from_data(w, out.shape());
}

// The final number: every output times its weight, added up.
static double final_number(const Fn &fn, const Inputs &in) {
  Tensor out = fn(in).contiguous();
  Tensor w = weights_for(out);
  double total = 0;
  for (index_t i = 0; i < out.numel(); i++) {
    total += static_cast<double>(out.data()[i]) * w.data()[i];
  }
  return total;
}

static std::string shape_text(const std::vector<index_t> &shape) {
  std::string s = "{";
  for (std::size_t i = 0; i < shape.size(); i++) {
    s += (i ? ", " : "") + std::to_string(shape[i]);
  }
  return s + "}";
}

// only = -1: every input wants a gradient. Otherwise just that one does, and
// the others must end up with none.
static void check(const char *name, const Fn &fn, Inputs in, int only = -1) {
  std::string problem;
  try {
    for (std::size_t p = 0; p < in.size(); p++) {
      in[p].set_requires_grad(only < 0 || p == static_cast<std::size_t>(only));
    }
    Tensor out = fn(in);
    (out * weights_for(out)).backward();

    for (std::size_t p = 0; p < in.size() && problem.empty(); p++) {
      const std::string who = "input " + std::to_string(p);
      Tensor grad = Tensor::zeros({});
      if (!in[p].requires_grad()) {
        try {
          grad = in[p].grad();
          problem = who + " got a gradient but never asked for one";
        } catch (const std::exception &) {
        }
        continue;
      }
      try {
        grad = in[p].grad().contiguous();
      } catch (const std::exception &) {
        problem = who + " got no gradient (record call or case missing?)";
        break;
      }
      if (grad.shape() != in[p].shape()) {
        problem = who + " has shape " + shape_text(in[p].shape()) +
                  " but its gradient is " + shape_text(grad.shape());
        break;
      }
      for (index_t i = 0; i < in[p].numel(); i++) {
        const float old = in[p].data()[i];
        const float up = old + 0.01f, down = old - 0.01f;
        in[p].data()[i] = up;
        const double high = final_number(fn, in);
        in[p].data()[i] = down;
        const double low = final_number(fn, in);
        in[p].data()[i] = old;

        const double nudge = (high - low) / (static_cast<double>(up) - down);
        const double ours = grad.data()[i];
        if (!(std::abs(nudge - ours) <= 0.01 + 0.01 * std::abs(nudge))) {
          problem = who + ", number " + std::to_string(i) + ": nudge says " +
                    std::to_string(nudge) + ", backward() says " +
                    std::to_string(ours);
          break;
        }
      }
    }
  } catch (const std::exception &e) {
    problem = std::string("threw: ") + e.what();
  }

  if (problem.empty()) {
    std::printf("%-28s PASS\n", name);
  } else {
    std::printf("%-28s FAIL  %s\n", name, problem.c_str());
    failures++;
  }
}

// first.backward() has to work, then second.backward() has to refuse.
static void check_reuse_throws(const char *name, Tensor first, Tensor second) {
  std::string problem;
  try {
    first.backward();
    try {
      second.backward();
      problem = "second backward() did not throw";
    } catch (const std::runtime_error &e) {
      if (std::string(e.what()).find("already been used") == std::string::npos) {
        problem = std::string("second backward() threw: ") + e.what();
      }
    }
  } catch (const std::exception &e) {
    problem = std::string("threw: ") + e.what();
  }

  if (problem.empty()) {
    std::printf("%-28s PASS\n", name);
  } else {
    std::printf("%-28s FAIL  %s\n", name, problem.c_str());
    failures++;
  }
}

int main() {
  const Tensor a = Tensor::from_data({1.5f, -2, 3, 0.5f, -1, 2.5f}, {2, 3});
  const Tensor b = Tensor::from_data({2, 1.5f, -3, 4, 2.5f, -1.5f}, {2, 3});
  const Tensor pos = Tensor::from_data({1.5f, 2, 3, 0.5f, 1, 2.5f}, {2, 3});
  const Tensor right = Tensor::from_data({3, -4, 5, 6, 1, 2}, {3, 2});
  const Tensor row = Tensor::from_data({2, -1, 0.5f}, {3});
  const Tensor row1 = Tensor::from_data({2, -1, 0.5f}, {1, 3});
  const Tensor col = Tensor::from_data({2, -1.5f}, {2, 1});
  const Tensor one = Tensor::from_data({2}, {});

  // 3D, all 24 numbers different, so max has no ties.
  std::vector<float> c(24);
  for (std::size_t i = 0; i < c.size(); i++) {
    c[i] = 0.5f * static_cast<float>(static_cast<int>(i * 7 % 24) - 11);
  }
  const Tensor cube = Tensor::from_data(c, {2, 3, 4});
  const Tensor gaps = Tensor::from_data({1.5f, -2, 3, 0.5f, -1, 2.5f},
                                        {1, 3, 1, 2});

  // Fresh copies, so tests don't share gradients.
  auto run = [](const char *name, const Fn &fn, const Inputs &in,
                int only = -1) {
    Inputs fresh;
    for (const Tensor &t : in) {
      fresh.push_back(t + 0.0f);
    }
    check(name, fn, fresh, only);
  };

  std::printf("-- elementwise\n");
  run("add", [](const Inputs &t) { return t[0] + t[1]; }, {a, b});
  run("sub", [](const Inputs &t) { return t[0] - t[1]; }, {a, b});
  run("mul", [](const Inputs &t) { return t[0] * t[1]; }, {a, b});
  run("div", [](const Inputs &t) { return t[0] / t[1]; }, {a, b});
  run("same tensor twice", [](const Inputs &t) { return t[0] * t[0]; }, {a});

  std::printf("-- unary\n");
  run("neg", [](const Inputs &t) { return -t[0]; }, {a});
  run("exp", [](const Inputs &t) { return t[0].exp(); }, {a});
  run("log", [](const Inputs &t) { return t[0].log(); }, {pos});
  run("sqrt", [](const Inputs &t) { return t[0].sqrt(); }, {pos});
  run("abs", [](const Inputs &t) { return t[0].abs(); }, {a});
  run("relu", [](const Inputs &t) { return t[0].relu(); }, {a});

  std::printf("-- matmul and reductions\n");
  run("matmul", [](const Inputs &t) { return t[0].matmul(t[1]); }, {a, right});
  run("sum", [](const Inputs &t) { return t[0].sum(); }, {a});
  run("mean", [](const Inputs &t) { return t[0].mean(); }, {a});

  std::printf("-- views and layout\n");
  run("view", [](const Inputs &t) { return t[0].view({4, 6}); }, {cube});
  run("unsqueeze", [](const Inputs &t) { return t[0].unsqueeze(1); }, {cube});
  run("squeeze(dim)", [](const Inputs &t) { return t[0].squeeze(2); }, {gaps});
  run("squeeze()", [](const Inputs &t) { return t[0].squeeze(); }, {gaps});
  run("contiguous (transposed)",
      [](const Inputs &t) { return t[0].transpose(0, 2).contiguous(); },
      {cube});
  run("expand {3} to {2, 3}",
      [](const Inputs &t) { return t[0].expand({2, 3}); }, {row});
  run("expand {2, 1} to {2, 3}",
      [](const Inputs &t) { return t[0].expand({2, 3}); }, {col});
  run("transpose", [](const Inputs &t) { return t[0].transpose(0, 2); },
      {cube});
  run("permute", [](const Inputs &t) { return t[0].permute({2, 0, 1}); },
      {cube});
  run("narrow", [](const Inputs &t) { return t[0].narrow(1, 1, 2); }, {cube});
  run("select", [](const Inputs &t) { return t[0].select(1, 2); }, {cube});
  run("reshape (transposed)",
      [](const Inputs &t) { return t[0].transpose(0, 2).reshape({6, 4}); },
      {cube});
  run("flatten (transposed)",
      [](const Inputs &t) { return t[0].transpose(0, 2).flatten(); }, {cube});

  std::printf("-- reductions along a dim\n");
  run("sum(dim)", [](const Inputs &t) { return t[0].sum(1); }, {cube});
  run("sum(dim, keepdim)", [](const Inputs &t) { return t[0].sum(1, true); },
      {cube});
  run("mean(dim)", [](const Inputs &t) { return t[0].mean(1); }, {cube});
  run("mean(dim, keepdim)", [](const Inputs &t) { return t[0].mean(1, true); },
      {cube});
  run("max()", [](const Inputs &t) { return t[0].max(); }, {cube});
  run("max(dim)", [](const Inputs &t) { return t[0].max(1); }, {cube});
  run("max(dim, keepdim)", [](const Inputs &t) { return t[0].max(1, true); },
      {cube});

  std::printf("-- broadcasting\n");
  run("{2, 3} + {3}", [](const Inputs &t) { return t[0] + t[1]; }, {a, row});
  run("{2, 3} + {1, 3}", [](const Inputs &t) { return t[0] + t[1]; },
      {a, row1});
  run("{2, 3} * {2, 1}", [](const Inputs &t) { return t[0] * t[1]; }, {a, col});
  run("{2, 3} * {}", [](const Inputs &t) { return t[0] * t[1]; }, {a, one});

  std::printf("-- only one input wants a gradient\n");
  auto one_sided = [&run](const std::string &name, const Fn &fn,
                          const Inputs &in) {
    run((name + ", left only").c_str(), fn, in, 0);
    run((name + ", right only").c_str(), fn, in, 1);
  };
  one_sided("add", [](const Inputs &t) { return t[0] + t[1]; }, {a, b});
  one_sided("sub", [](const Inputs &t) { return t[0] - t[1]; }, {a, b});
  one_sided("mul", [](const Inputs &t) { return t[0] * t[1]; }, {a, b});
  one_sided("div", [](const Inputs &t) { return t[0] / t[1]; }, {a, b});
  one_sided("matmul", [](const Inputs &t) { return t[0].matmul(t[1]); },
            {a, right});

  std::printf("-- reusing a graph\n");
  {
    Tensor x = a + 0.0f;
    x.set_requires_grad(true);
    Tensor loss = (x * x).sum();
    check_reuse_throws("backward() twice", loss, loss);
  }
  {
    Tensor x = a + 0.0f;
    x.set_requires_grad(true);
    Tensor shared = x * x;
    check_reuse_throws("two losses, shared tensor", shared.sum(),
                       shared.mean());
  }

  std::printf("-- all together\n");
  run("small network",
      [](const Inputs &t) {
        Tensor hidden = (t[0].matmul(t[1]) + t[2]).relu();
        Tensor err = hidden.matmul(t[3]) - 1.0f;
        return (err * err).mean();
      },
      {a, right, Tensor::from_data({0.5f, -0.25f}, {1, 2}),
       Tensor::from_data({0.3f, -0.2f, 0.1f, 0.4f}, {2, 2})});

  if (failures == 0) {
    std::printf("\nAll gradients are right.\n");
  } else {
    std::printf("\n%d to go.\n", failures);
  }
  return failures == 0 ? 0 : 1;
}
