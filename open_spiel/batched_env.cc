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

#include "open_spiel/batched_env.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {

BatchedEnv::BatchedEnv(std::shared_ptr<const Game> game, int num_envs,
                       uint64_t seed, bool history_tensor)
    : game_(std::move(game)),
      num_envs_(num_envs),
      num_players_(game_->NumPlayers()),
      num_actions_(game_->NumDistinctActions()),
      info_state_size_(game_->InformationStateTensorSize()),
      history_tensor_size_(history_tensor ? game_->HistoryTensorSize() : 0) {
  SPIEL_CHECK_GT(num_envs_, 0);
  const GameType& type = game_->GetType();
  if (type.dynamics != GameType::Dynamics::kSequential) {
    SpielFatalError(absl::StrCat("BatchedEnv needs a sequential game, got ",
                                 type.short_name));
  }
  if (!type.provides_information_state_tensor) {
    SpielFatalError(absl::StrCat(
        "BatchedEnv needs information state tensors, which ", type.short_name,
        " does not provide"));
  }
  states_.resize(num_envs_);
  rngs_.reserve(num_envs_);
  for (int i = 0; i < num_envs_; ++i) rngs_.emplace_back(seed + i);

  info_state_.assign(static_cast<size_t>(num_envs_) * info_state_size_, 0.f);
  history_tensor_.assign(static_cast<size_t>(num_envs_) * history_tensor_size_,
                         0.f);
  legal_mask_.assign(static_cast<size_t>(num_envs_) * num_actions_, 0);
  current_player_.assign(num_envs_, kInvalidPlayer);
  phase_.assign(num_envs_, -1);
  reward_.assign(num_envs_, 0.f);
  done_.assign(num_envs_, 0);
}

void BatchedEnv::PlayChance(int i) {
  State& state = *states_[i];
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  while (state.IsChanceNode()) {
    state.ApplyAction(SampleAction(state.ChanceOutcomes(), uniform(rngs_[i]))
                          .first);
  }
}

void BatchedEnv::NewEpisode(int i) {
  states_[i] = game_->NewInitialState();
  PlayChance(i);
  if (states_[i]->IsTerminal()) {
    SpielFatalError("BatchedEnv: episode ended before its first decision");
  }
}

void BatchedEnv::WriteObservation(int i) {
  const State& state = *states_[i];
  const Player player = state.CurrentPlayer();
  if (player < 0) {
    SpielFatalError(absl::StrCat(
        "BatchedEnv: env ", i, " is not at a decision node (player ", player,
        "); simultaneous-move games are not supported"));
  }
  current_player_[i] = player;
  phase_[i] = state.PhaseId();
  state.InformationStateTensor(
      player, absl::MakeSpan(info_state_.data() +
                                 static_cast<size_t>(i) * info_state_size_,
                             info_state_size_));
  if (has_history_tensor()) {
    state.HistoryTensor(
        player,
        absl::MakeSpan(history_tensor_.data() +
                           static_cast<size_t>(i) * history_tensor_size_,
                       history_tensor_size_));
  }
  uint8_t* mask = legal_mask_.data() + static_cast<size_t>(i) * num_actions_;
  std::fill(mask, mask + num_actions_, 0);
  for (Action a : state.LegalActions()) mask[a] = 1;
}

void BatchedEnv::Reset() {
  for (int i = 0; i < num_envs_; ++i) {
    NewEpisode(i);
    reward_[i] = 0.f;
    done_[i] = 0;
    WriteObservation(i);
  }
}

void BatchedEnv::Step(const int32_t* actions) {
  for (int i = 0; i < num_envs_; ++i) {
    if (states_[i] == nullptr) SpielFatalError("BatchedEnv: Step before Reset");
    const int32_t action = actions[i];
    if (action < 0 || action >= num_actions_ ||
        !legal_mask_[static_cast<size_t>(i) * num_actions_ + action]) {
      SpielFatalError(absl::StrCat("BatchedEnv: illegal action ", action,
                                   " in env ", i, " at state\n",
                                   states_[i]->ToString()));
    }
    State& state = *states_[i];
    state.ApplyAction(action);
    PlayChance(i);
    reward_[i] = static_cast<float>(state.Rewards()[0]);
    done_[i] = state.IsTerminal() ? 1 : 0;
    if (done_[i]) NewEpisode(i);
    WriteObservation(i);
  }
}

void BatchedEnv::AllInfoStates(float* out) const {
  for (int i = 0; i < num_envs_; ++i) {
    for (Player p = 0; p < num_players_; ++p) {
      float* row = out + (static_cast<size_t>(i) * num_players_ + p) *
                             info_state_size_;
      states_[i]->InformationStateTensor(p,
                                         absl::MakeSpan(row, info_state_size_));
    }
  }
}

std::unique_ptr<State> BatchedEnv::CloneState(int i) const {
  SPIEL_CHECK_GE(i, 0);
  SPIEL_CHECK_LT(i, num_envs_);
  SPIEL_CHECK_TRUE(states_[i] != nullptr);
  return states_[i]->Clone();
}

}  // namespace open_spiel
