"""Phase 4c: ``LLMPlayer.decide``. States given as a player would say them must reach exactly the decision nodes,
and past hands exactly the prompt text, that training used; the probabilities must be the training readout's."""

import random

import pytest
import torch

from pokerjev.llm.leduc_text import WORDS, _owed, _paths, action_word, hand_text, legal_words, query_text
from pokerjev.llm.player import LeducHand, LeducState, LLMPlayer, RiverState, leduc_hands, leduc_query, river_query
from pokerjev.llm.river_text import LETTERS, options, prefix_text
from pokerjev.llm.river_text import _paths as river_paths
from pokerjev.opponents import population as pop
from pokerjev.opponents.simulate import pack, play
from pokerjev.opponents.train import equilibrium_tables

transformers = pytest.importorskip("transformers")

LABEL = "JQK"


def _played(n=60, seed=3):
    game = pop.game()
    opp = pop.profiles(pop.sample_styles(1, torch.Generator().manual_seed(seed)))
    return game, play(game, pack(equilibrium_tables("cpu")), pack(opp), torch.arange(n) % 2,
                      torch.zeros(n, dtype=torch.long), torch.Generator().manual_seed(seed))


def _as_told(game, hands, g) -> LeducHand:
    """A simulated hand, described as a player would: only what they saw."""
    words = []
    for j in range(hands.actions.shape[1]):
        code = int(hands.actions[g, j])
        if code < 0:
            break
        words.append(action_word(code, _owed(game.decision_nodes[int(hands.decisions[g, j])])))
    me = int(hands.learner_seat[g])
    return LeducHand(card=LABEL[game.rank(int(hands.cards[g, me]))], acts_first=me == 0, actions=words,
                     board=LABEL[game.rank(int(hands.board[g]))] if bool(hands.board_dealt[g]) else None,
                     opponent_card=LABEL[game.rank(int(hands.cards[g, 1 - me]))] if bool(hands.showdown[g]) else None)


def test_past_hands_are_written_exactly_as_in_training():
    game, hands = _played()
    told = [_as_told(game, hands, g) for g in range(hands.cards.shape[0])]
    rebuilt = leduc_hands(game, told)
    for g in range(len(told)):
        assert hand_text(game, rebuilt, g, g + 1) == hand_text(game, hands, g, g + 1)


def test_every_leduc_decision_is_reached_by_its_actions():
    # Leduc's tree has a node per board card, so a board of either suit of a rank reaches a twin node with the same
    # prompt (suits never show): that prompt is what must match.
    game = pop.game()
    for i, node in enumerate(game.decision_nodes):
        words = [s[2] for s in _paths(game)[i] if s[0] == "act"]
        board = next((LABEL[game.rank(s[1])] for s in _paths(game)[i] if s[0] == "board"), None)
        state = LeducState(card="Q", acts_first=node.player == 0, actions=words, board=board)
        got, card = leduc_query(game, state)
        assert query_text(game, got, card) == query_text(game, i, card) and game.rank(card) == 1
        assert game.decision_nodes[got].contrib == node.contrib


@pytest.mark.parametrize("pot,stack", [(100, 400), (60, 470)])
def test_every_river_decision_is_reached_by_its_actions(pot, stack):
    from pokerjev.llm.river_text import tree

    for i in range(len(tree(pot, stack).decision_nodes)):
        texts = [text for _, text in river_paths(pot, stack)[i]]
        for actions in (texts, [t.replace(" (all-in)", "") for t in texts]):
            board, (p, s, node, hand) = river_query(RiverState("Ks 9d 5h 2c 2s", "Ac Kd", pot, stack, actions))
            assert (p, s, node) == (pot, stack, i) and board == ["Ks", "9d", "5h", "2c", "2s"]


@pytest.mark.parametrize("state,history,message", [
    (LeducState("K", True, ["check", "raise"]), (), "not legal"),
    (LeducState("K", True, ["check"]), (), "opponent's turn"),
    (LeducState("K", True, ["check", "check"]), (), "give the board card"),
    (LeducState("K", True, [], board="J"), (), "did not reach the second round"),
    (LeducState("K", True), [LeducHand("K", True, ["bet", "call", "check", "check"], board="J")], "opponent's card"),
    (LeducState("K", True), [LeducHand("K", True, ["bet", "fold"], opponent_card="Q")], "was not shown"),
    (LeducState("K", True), [LeducHand("K", True, ["bet", "call", "check", "check"], "K", "K")], "only 2 cards"),
    (RiverState("Ks 9d 5h 2c 2s", "Ac Kd", 100, 400, ["bet 70"]), (), "not an option"),
    (RiverState("Ks 9d 5h 2c 2s", "Ac Ks", 100, 400), (), "appears twice"),
    (RiverState("Ks 9d 5h 2c 2s", "Ac Kd", 100, 400, ["check", "check"]), (), "the hand is over"),
])
def test_impossible_states_are_refused(state, history, message):
    player = LLMPlayer(None, None)
    with pytest.raises(ValueError, match=message):
        player.probabilities(state, history)


class FakeCodec:
    """Character-level ids, for a tiny random model (as in test_leduc_llm)."""

    word_ids = {w: i + 1 for i, w in enumerate(WORDS)}

    def token_id(self, text):
        return 6 + LETTERS.index(text)

    def prefix_ids(self, text):
        return [10 + ord(c) % 50 for c in text[-300:]]

    def query_ids(self, text):
        return [10 + ord(c) % 50 for c in text]


@pytest.fixture(scope="module")
def player():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=4096)
    return LLMPlayer(Qwen3ForCausalLM(cfg).eval(), FakeCodec(), temperature=0.7)


def test_leduc_probabilities_are_the_training_readout(player):
    game, hands = _played(8)
    told = [_as_told(game, hands, g) for g in range(8)]
    state = LeducState("K", acts_first=False, actions=["bet"])
    probs = player.probabilities(state, told)
    node, card = leduc_query(game, state)
    llm = player._leduc_llm()
    want = llm.log_policy(llm.prefix_ids(hands, range(8)), [(node, card)])[0].exp()
    assert list(probs) == [w for _, w in legal_words(game.decision_nodes[node])] == ["fold", "call", "raise"]
    assert torch.allclose(torch.tensor(list(probs.values())), want.double()[[0, 1, 2]].float(), atol=1e-6)
    assert abs(sum(probs.values()) - 1) < 1e-6


def test_river_probabilities_cover_the_options_and_decide_follows_them(player):
    state = RiverState("Ks 9d 5h 2c 2s", "Ac Kd", 100, 400, ["check", "bet 50"])
    probs = player.probabilities(state)
    assert list(probs) == [text for _, text in options(100, 400, river_query(state)[1][2])]
    assert abs(sum(probs.values()) - 1) < 1e-6 and len(probs) == 5
    assert player.decide(state, greedy=True).action == max(probs, key=probs.get)
    rng = random.Random(0)
    seen = {player.decide(state, rng=rng).action for _ in range(200)}
    assert seen <= set(probs) and len(seen) > 1  # a random model's strategy is mixed
    llm = player._river_llm()
    board, query = river_query(state)
    want = llm.log_policy(player.codec.prefix_ids(prefix_text(board, 100, 400)), [query])[0].exp()[:5]
    assert torch.allclose(torch.tensor(list(probs.values())), want.float(), atol=1e-6)
    with pytest.raises(ValueError, match="no history"):
        player.probabilities(state, [LeducHand("K", True, ["bet", "fold"])])
