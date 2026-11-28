// Copyright 2026 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "open_spiel/python/pybind11/batched_env.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "absl/strings/str_cat.h"
#include "open_spiel/batched_env.h"
#include "open_spiel/python/pybind11/pybind11.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace {

namespace py = ::pybind11;

// A numpy view of a BatchedEnv buffer. `self` (the Python BatchedEnv) is the
// base object, so the env outlives every view of it. Views are writeable only
// so that torch.from_numpy accepts them without a warning; writing to them
// changes nothing the env reads.
template <typename T>
py::array View(py::handle self, py::dtype dtype, std::vector<py::ssize_t> shape,
               T* data) {
  return py::array(std::move(dtype), std::move(shape), data, self);
}

}  // namespace

void init_pyspiel_batched_env(py::module& m) {
  py::class_<BatchedEnv>(m, "BatchedEnv", R"doc(
N episodes of a sequential game stepped together, for RL rollouts.

step(actions) applies actions[i] in env i, plays out chance nodes and restarts
finished episodes, all in C++ with the GIL released. Afterwards `reward` and
`done` describe that transition (player 0's reward) and the other arrays
describe each env's next decision. The arrays are zero-copy numpy views of
buffers the env owns: they are overwritten by the next reset()/step(), so copy
what you need to keep.
)doc")
      .def(py::init<std::shared_ptr<const Game>, int, uint64_t, bool>(),
           py::arg("game"), py::arg("num_envs"), py::arg("seed"),
           py::arg("history_tensor") = false)
      .def("reset", &BatchedEnv::Reset, py::call_guard<py::gil_scoped_release>())
      .def(
          "step",
          [](BatchedEnv& env,
             py::array_t<int32_t, py::array::c_style | py::array::forcecast>
                 actions) {
            if (actions.ndim() != 1 || actions.shape(0) != env.num_envs()) {
              SpielFatalError(absl::StrCat("BatchedEnv.step: expected ",
                                           env.num_envs(), " actions"));
            }
            const int32_t* data = actions.data();
            py::gil_scoped_release release;
            env.Step(data);
          },
          py::arg("actions"))
      .def_property_readonly("num_envs", &BatchedEnv::num_envs)
      .def_property_readonly("num_players", &BatchedEnv::num_players)
      .def_property_readonly("num_distinct_actions",
                             &BatchedEnv::num_distinct_actions)
      .def_property_readonly("info_state_size", &BatchedEnv::info_state_size)
      .def_property_readonly("history_tensor_size",
                             &BatchedEnv::history_tensor_size)
      .def_property_readonly("game", &BatchedEnv::game)
      .def_property_readonly(
          "info_state",
          [](py::object self) {
            auto& env = self.cast<BatchedEnv&>();
            return View(self, py::dtype::of<float>(),
                        {env.num_envs(), env.info_state_size()},
                        env.info_state());
          })
      .def_property_readonly(
          "history_tensor",
          [](py::object self) -> py::object {
            auto& env = self.cast<BatchedEnv&>();
            if (!env.has_history_tensor()) return py::none();
            return View(self, py::dtype::of<float>(),
                        {env.num_envs(), env.history_tensor_size()},
                        env.history_tensor());
          })
      .def_property_readonly(
          "legal_mask",
          [](py::object self) {
            auto& env = self.cast<BatchedEnv&>();
            return View(self, py::dtype("bool"),
                        {env.num_envs(), env.num_distinct_actions()},
                        env.legal_mask());
          })
      .def_property_readonly(
          "current_player",
          [](py::object self) {
            auto& env = self.cast<BatchedEnv&>();
            return View(self, py::dtype::of<int32_t>(), {env.num_envs()},
                        env.current_player());
          })
      .def_property_readonly(
          "phase",
          [](py::object self) {
            auto& env = self.cast<BatchedEnv&>();
            return View(self, py::dtype::of<int32_t>(), {env.num_envs()},
                        env.phase());
          })
      .def_property_readonly(
          "reward",
          [](py::object self) {
            auto& env = self.cast<BatchedEnv&>();
            return View(self, py::dtype::of<float>(), {env.num_envs()},
                        env.reward());
          })
      .def_property_readonly(
          "done",
          [](py::object self) {
            auto& env = self.cast<BatchedEnv&>();
            return View(self, py::dtype("bool"), {env.num_envs()}, env.done());
          })
      .def(
          "all_info_states",
          [](const BatchedEnv& env) {
            py::array_t<float> out(std::vector<py::ssize_t>{
                env.num_envs(), env.num_players(), env.info_state_size()});
            float* data = out.mutable_data();
            {
              py::gil_scoped_release release;
              env.AllInfoStates(data);
            }
            return out;
          },
          "Every seat's information state tensor, a new [N, P, D] array.")
      .def(
          "clone_state",
          [](const BatchedEnv& env, int i) { return env.CloneState(i); },
          py::arg("i"), "A copy of env i's current state.");
}

}  // namespace open_spiel
