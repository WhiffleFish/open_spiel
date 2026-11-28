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

#ifndef OPEN_SPIEL_BATCHED_ENV_H_
#define OPEN_SPIEL_BATCHED_ENV_H_

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "open_spiel/spiel.h"

namespace open_spiel {

// N independent episodes of a sequential, turn-based game, stepped together.
//
// Designed for RL rollouts: one Step() applies an action in every env, plays
// out chance nodes, restarts finished episodes, and writes everything a learner
// needs about the next decision of each env into preallocated, contiguous
// row-major buffers (row i = env i). The buffers are allocated once and never
// move, so callers may hold pointers (or zero-copy array views) to them; their
// contents are valid until the next Reset()/Step().
//
// Chance outcomes are sampled with a per-env std::mt19937_64 seeded with
// seed + i, so a run is deterministic given the seed and the actions.
class BatchedEnv {
 public:
  BatchedEnv(std::shared_ptr<const Game> game, int num_envs, uint64_t seed,
             bool history_tensor = false);

  // Starts a new episode in every env and advances to its first decision.
  void Reset();

  // Applies actions[i] in env i (actions must have num_envs entries and each
  // must be legal), plays out chance nodes, and restarts envs whose episode
  // ended. reward()/done() then describe that transition and the observation
  // buffers describe the decision each env is now at (for a finished env, the
  // first decision of its new episode).
  void Step(const int32_t* actions);

  int num_envs() const { return num_envs_; }
  int num_players() const { return num_players_; }
  int num_distinct_actions() const { return num_actions_; }
  int info_state_size() const { return info_state_size_; }
  int history_tensor_size() const { return history_tensor_size_; }
  bool has_history_tensor() const { return history_tensor_size_ > 0; }
  const std::shared_ptr<const Game>& game() const { return game_; }

  // [N, info_state_size]: the acting seat's information state tensor.
  float* info_state() { return info_state_.data(); }
  // [N, history_tensor_size]: the acting seat's State::HistoryTensor, or
  // nullptr if the env was built without history tensors.
  float* history_tensor() {
    return has_history_tensor() ? history_tensor_.data() : nullptr;
  }
  // [N, num_distinct_actions]: 1 for the acting seat's legal actions.
  uint8_t* legal_mask() { return legal_mask_.data(); }
  // [N]: the acting seat.
  int32_t* current_player() { return current_player_.data(); }
  // [N]: State::PhaseId() of the decision state (-1 if the game has none).
  int32_t* phase() { return phase_.data(); }
  // [N]: player 0's reward for the transition caused by the last Step().
  float* reward() { return reward_.data(); }
  // [N]: 1 if env i's episode ended on the last Step().
  uint8_t* done() { return done_.data(); }

  // Writes every seat's information state tensor for every env's current
  // state into out, shape [N, num_players, info_state_size]. On demand, as it
  // is num_players times the work of the per-step buffer.
  void AllInfoStates(float* out) const;

  // Copy of env i's current state, for tests and diagnostics.
  std::unique_ptr<State> CloneState(int i) const;

 private:
  void NewEpisode(int i);
  void PlayChance(int i);
  void WriteObservation(int i);

  std::shared_ptr<const Game> game_;
  int num_envs_;
  int num_players_;
  int num_actions_;
  int info_state_size_;
  int history_tensor_size_;

  std::vector<std::unique_ptr<State>> states_;
  std::vector<std::mt19937_64> rngs_;

  std::vector<float> info_state_;
  std::vector<float> history_tensor_;
  std::vector<uint8_t> legal_mask_;
  std::vector<int32_t> current_player_;
  std::vector<int32_t> phase_;
  std::vector<float> reward_;
  std::vector<uint8_t> done_;
};

}  // namespace open_spiel

#endif  // OPEN_SPIEL_BATCHED_ENV_H_
