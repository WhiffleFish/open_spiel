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

#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace {

constexpr int kNumEnvs = 16;

// Picks a uniformly random legal action in every env from the legal mask.
std::vector<int32_t> RandomActions(BatchedEnv& env, std::mt19937& rng) {
  std::vector<int32_t> actions(env.num_envs());
  const int A = env.num_distinct_actions();
  for (int i = 0; i < env.num_envs(); ++i) {
    std::vector<int32_t> legal;
    for (int a = 0; a < A; ++a) {
      if (env.legal_mask()[i * A + a]) legal.push_back(a);
    }
    SPIEL_CHECK_FALSE(legal.empty());
    actions[i] = legal[rng() % legal.size()];
  }
  return actions;
}

// The buffers agree with the state they describe.
void CheckBuffers(BatchedEnv& env) {
  const int D = env.info_state_size();
  const int H = env.history_tensor_size();
  const int A = env.num_distinct_actions();
  for (int i = 0; i < env.num_envs(); ++i) {
    std::unique_ptr<State> state = env.CloneState(i);
    SPIEL_CHECK_FALSE(state->IsTerminal());
    SPIEL_CHECK_FALSE(state->IsChanceNode());
    const Player p = state->CurrentPlayer();
    SPIEL_CHECK_EQ(env.current_player()[i], p);
    SPIEL_CHECK_EQ(env.phase()[i], state->PhaseId());
    std::vector<float> info = state->InformationStateTensor(p);
    for (int k = 0; k < D; ++k) SPIEL_CHECK_EQ(env.info_state()[i * D + k], info[k]);
    if (H > 0) {
      std::vector<float> hist = state->HistoryTensor(p);
      for (int k = 0; k < H; ++k) {
        SPIEL_CHECK_EQ(env.history_tensor()[i * H + k], hist[k]);
      }
    }
    std::vector<uint8_t> mask(A, 0);
    for (Action a : state->LegalActions()) mask[a] = 1;
    for (int a = 0; a < A; ++a) SPIEL_CHECK_EQ(env.legal_mask()[i * A + a], mask[a]);
  }
}

void TestBuffersMatchStates() {
  std::shared_ptr<const Game> game = LoadGame("euchre");
  BatchedEnv env(game, kNumEnvs, /*seed=*/7, /*history_tensor=*/true);
  env.Reset();
  CheckBuffers(env);
  std::mt19937 rng(1);
  int episodes = 0;
  for (int t = 0; t < 400; ++t) {
    // Replay each env's step on a clone to get the expected reward/done.
    std::vector<int32_t> actions = RandomActions(env, rng);
    std::vector<std::unique_ptr<State>> before;
    for (int i = 0; i < kNumEnvs; ++i) before.push_back(env.CloneState(i));
    env.Step(actions.data());
    for (int i = 0; i < kNumEnvs; ++i) {
      before[i]->ApplyAction(actions[i]);
      const bool terminal_after_action = before[i]->IsTerminal();
      if (env.done()[i]) {
        ++episodes;
        // The finished episode is replaced by a fresh one at its first decision.
        std::unique_ptr<State> now = env.CloneState(i);
        std::unique_ptr<State> fresh = game->NewInitialState();
        while (fresh->IsChanceNode()) {
          fresh->ApplyAction(now->History()[fresh->History().size()]);
        }
        SPIEL_CHECK_EQ(fresh->History(), now->History());
        // A euchre hand ends on a card play, so the reward is its return.
        SPIEL_CHECK_TRUE(terminal_after_action);
        SPIEL_CHECK_EQ(env.reward()[i], static_cast<float>(before[i]->Returns()[0]));
      } else {
        SPIEL_CHECK_FALSE(terminal_after_action);
        SPIEL_CHECK_EQ(env.reward()[i], 0.f);
        // History continues from the old one (plus any chance outcomes).
        std::vector<Action> old_history = before[i]->History();
        std::vector<Action> new_history = env.CloneState(i)->History();
        SPIEL_CHECK_GE(new_history.size(), old_history.size());
        for (int k = 0; k < old_history.size(); ++k) {
          SPIEL_CHECK_EQ(old_history[k], new_history[k]);
        }
      }
    }
    CheckBuffers(env);
  }
  SPIEL_CHECK_GT(episodes, kNumEnvs);
}

void TestAllInfoStates() {
  std::shared_ptr<const Game> game = LoadGame("euchre");
  BatchedEnv env(game, kNumEnvs, /*seed=*/3);
  env.Reset();
  std::mt19937 rng(2);
  for (int t = 0; t < 13; ++t) env.Step(RandomActions(env, rng).data());
  const int P = env.num_players(), D = env.info_state_size();
  std::vector<float> all(kNumEnvs * P * D, -1.f);
  env.AllInfoStates(all.data());
  for (int i = 0; i < kNumEnvs; ++i) {
    std::unique_ptr<State> state = env.CloneState(i);
    for (int p = 0; p < P; ++p) {
      std::vector<float> info = state->InformationStateTensor(p);
      for (int k = 0; k < D; ++k) {
        SPIEL_CHECK_EQ(all[(i * P + p) * D + k], info[k]);
      }
    }
  }
}

std::vector<std::vector<Action>> Histories(const BatchedEnv& env) {
  std::vector<std::vector<Action>> out;
  for (int i = 0; i < env.num_envs(); ++i) out.push_back(env.CloneState(i)->History());
  return out;
}

void TestDeterminism() {
  std::shared_ptr<const Game> game = LoadGame("euchre");
  BatchedEnv a(game, kNumEnvs, /*seed=*/11), b(game, kNumEnvs, /*seed=*/11);
  BatchedEnv c(game, kNumEnvs, /*seed=*/12);
  a.Reset();
  b.Reset();
  c.Reset();
  SPIEL_CHECK_EQ(Histories(a), Histories(b));
  // Env i of seed 11 is env i - 1 of seed 12 (both seeded with 11 + i).
  for (int i = 1; i < kNumEnvs; ++i) {
    SPIEL_CHECK_EQ(a.CloneState(i)->History(), c.CloneState(i - 1)->History());
  }
  // Different envs get different deals.
  SPIEL_CHECK_NE(a.CloneState(0)->History(), a.CloneState(1)->History());
  std::mt19937 rng(5);
  for (int t = 0; t < 200; ++t) {
    std::vector<int32_t> actions = RandomActions(a, rng);
    a.Step(actions.data());
    b.Step(actions.data());
    SPIEL_CHECK_EQ(Histories(a), Histories(b));
  }
}

void TestIllegalActionIsFatal() {
  std::shared_ptr<const Game> game = LoadGame("euchre");
  BatchedEnv env(game, 2, /*seed=*/0);
  env.Reset();
  const int A = env.num_distinct_actions();
  std::vector<int32_t> actions(2, -1);
  for (int i = 0; i < 2; ++i) {
    for (int a = 0; a < A; ++a) {
      if (!env.legal_mask()[i * A + a]) {
        actions[i] = a;
        break;
      }
    }
  }
  bool raised = false;
  try {
    env.Step(actions.data());
  } catch (const std::runtime_error&) {
    raised = true;
  }
  SPIEL_CHECK_TRUE(raised);
}

}  // namespace
}  // namespace open_spiel

int main(int argc, char** argv) {
  open_spiel::TestBuffersMatchStates();
  open_spiel::TestAllInfoStates();
  open_spiel::TestDeterminism();
  // SpielFatalError throws only once a handler that throws is installed.
  open_spiel::SetErrorHandler([](const std::string& msg) {
    throw std::runtime_error(msg);
  });
  open_spiel::TestIllegalActionIsFatal();
}
