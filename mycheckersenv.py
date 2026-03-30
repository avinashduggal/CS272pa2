import functools
import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv
from pettingzoo.utils.agent_selector import agent_selector as AgentSelector
from pettingzoo.utils import wrappers

BOARD_SIZE = 6

EMPTY = 0
RED_MAN = 1
RED_KING = 2
BLACK_MAN = 3
BLACK_KING = 4

DIRECTIONS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
NUM_DIRS = len(DIRECTIONS)
ACTION_SIZE = BOARD_SIZE * BOARD_SIZE * NUM_DIRS * 2

MAX_MOVES = 200

def env(render_mode=None):
    """Create a 6x6 Checkers environment with standard wrappers."""
    internal_env = raw_env(render_mode=render_mode)
    internal_env = wrappers.AssertOutOfBoundsWrapper(internal_env)
    internal_env = wrappers.OrderEnforcingWrapper(internal_env)
    return internal_env


class raw_env(AECEnv):
    """6x6 Checkers as a PettingZoo AEC (Agent Environment Cycle) environment.
    Two players alternate turns moving pieces diagonally on a 6x6 board.
    Captures are mandatory and pieces become kings on the opponent's back row.
    """

    metadata = {"render_modes": ["human", "ansi"], "name": "checkers_v0"}

    def __init__(self, render_mode=None):
        super().__init__()
        self.possible_agents = ["player_0", "player_1"]
        self.render_mode = render_mode

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return spaces.Dict(
            {
                "observation": spaces.Box(
                    low=0, high=1, shape=(BOARD_SIZE, BOARD_SIZE, 4), dtype=np.int8
                ),
                "action_mask": spaces.Box(
                    low=0, high=1, shape=(ACTION_SIZE,), dtype=np.int8
                ),
            }
        )

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.Discrete(ACTION_SIZE)

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]

        self.board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if (r + c) % 2 == 1:
                    if r < 2:
                        self.board[r, c] = RED_MAN
                    elif r >= BOARD_SIZE - 2:
                        self.board[r, c] = BLACK_MAN

        self.rewards = {a: 0 for a in self.agents}
        self._cumulative_rewards = {a: 0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}

        self.num_moves = 0
        self._must_continue_jump = False
        self._jump_piece_pos = None

        self._agent_selector = AgentSelector(self.agents)
        self.agent_selection = self._agent_selector.next()

    def observe(self, agent):
        obs = np.zeros((BOARD_SIZE, BOARD_SIZE, 4), dtype=np.int8)

        if agent == "player_0":
            own_man, own_king = RED_MAN, RED_KING
            opp_man, opp_king = BLACK_MAN, BLACK_KING
        else:
            own_man, own_king = BLACK_MAN, BLACK_KING
            opp_man, opp_king = RED_MAN, RED_KING

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                p = self.board[r, c]
                if p == own_man:
                    obs[r, c, 0] = 1
                elif p == own_king:
                    obs[r, c, 1] = 1
                elif p == opp_man:
                    obs[r, c, 2] = 1
                elif p == opp_king:
                    obs[r, c, 3] = 1

        return {"observation": obs, "action_mask": self._get_action_mask(agent)}

    def step(self, action):
        if (
            self.terminations[self.agent_selection]
            or self.truncations[self.agent_selection]
        ):
            self._was_dead_step(action)
            return

        agent = self.agent_selection
        other = "player_1" if agent == "player_0" else "player_0"

        self._cumulative_rewards[agent] = 0
        self._clear_rewards()

        from_r, from_c, to_r, to_c, is_jump = self._decode_action(action)

        piece = self.board[from_r, from_c]
        self.board[from_r, from_c] = EMPTY
        self.board[to_r, to_c] = piece

        if is_jump:
            mid_r = (from_r + to_r) // 2
            mid_c = (from_c + to_c) // 2
            self.board[mid_r, mid_c] = EMPTY

        promoted = False
        if piece == RED_MAN and to_r == BOARD_SIZE - 1:
            self.board[to_r, to_c] = RED_KING
            promoted = True
        elif piece == BLACK_MAN and to_r == 0:
            self.board[to_r, to_c] = BLACK_KING
            promoted = True

        self._must_continue_jump = False
        if is_jump and not promoted:
            if self._get_jumps_for_piece(to_r, to_c, agent):
                self._must_continue_jump = True
                self._jump_piece_pos = (to_r, to_c)

        self.num_moves += 1

        game_over = False

        opp_man = BLACK_MAN if agent == "player_0" else RED_MAN
        opp_king = BLACK_KING if agent == "player_0" else RED_KING
        if np.sum((self.board == opp_man) | (self.board == opp_king)) == 0:
            self.rewards[agent] = 1
            self.rewards[other] = -1
            self.terminations = {a: True for a in self.agents}
            game_over = True

        if not game_over and not self._must_continue_jump:
            if not self._get_legal_moves(other):
                self.rewards[agent] = 1
                self.rewards[other] = -1
                self.terminations = {a: True for a in self.agents}
                game_over = True

        if not game_over and not self._must_continue_jump:
            if self.num_moves >= MAX_MOVES:
                self.truncations = {a: True for a in self.agents}
                game_over = True

        if not self._must_continue_jump or game_over:
            self.agent_selection = self._agent_selector.next()

        self._accumulate_rewards()

        if self.render_mode == "human":
            self.render()

    def _encode_action(self, row, col, dr, dc, is_jump):
        """Encode a move into an integer action.

        Action = square * 8 + direction_index
        square  = row * 6 + col          (0-35)
        direction_index:
            0-3  step in DIRECTIONS order
            4-7  jump in DIRECTIONS order
        """
        square = row * BOARD_SIZE + col
        if is_jump:
            dr, dc = dr // 2, dc // 2
        dir_idx = DIRECTIONS.index((dr, dc))
        if is_jump:
            dir_idx += NUM_DIRS
        return square * (NUM_DIRS * 2) + dir_idx

    def _decode_action(self, action):
        """Decode an integer action to (from_r, from_c, to_r, to_c, is_jump)."""
        square, dir_idx = divmod(action, NUM_DIRS * 2)
        from_r, from_c = divmod(square, BOARD_SIZE)
        is_jump = dir_idx >= NUM_DIRS
        dr, dc = DIRECTIONS[dir_idx - NUM_DIRS if is_jump else dir_idx]
        mult = 2 if is_jump else 1
        return from_r, from_c, from_r + mult * dr, from_c + mult * dc, is_jump

    def _get_legal_moves(self, agent):
        """Return list of legal action ints.  Captures are mandatory."""
        if agent == "player_0":
            own = (RED_MAN, RED_KING)
            fwd = [(1, 1), (1, -1)]
        else:
            own = (BLACK_MAN, BLACK_KING)
            fwd = [(-1, 1), (-1, -1)]

        if self._must_continue_jump and agent == self.agent_selection:
            r, c = self._jump_piece_pos
            return self._get_jumps_for_piece(r, c, agent)

        simple_moves, jump_moves = [], []

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                piece = self.board[r, c]
                if piece not in own:
                    continue

                is_king = piece in (RED_KING, BLACK_KING)
                dirs = DIRECTIONS if is_king else fwd

                for dr, dc in dirs:
                    nr, nc = r + dr, c + dc
                    if (
                        0 <= nr < BOARD_SIZE
                        and 0 <= nc < BOARD_SIZE
                        and self.board[nr, nc] == EMPTY
                    ):
                        simple_moves.append(
                            self._encode_action(r, c, dr, dc, False)
                        )

                jump_moves.extend(self._get_jumps_for_piece(r, c, agent))

        return jump_moves if jump_moves else simple_moves

    def _get_jumps_for_piece(self, r, c, agent):
        """Return list of jump action ints for the piece at (r, c)."""
        piece = self.board[r, c]
        if agent == "player_0":
            opp = (BLACK_MAN, BLACK_KING)
            fwd = [(1, 1), (1, -1)]
        else:
            opp = (RED_MAN, RED_KING)
            fwd = [(-1, 1), (-1, -1)]

        is_king = piece in (RED_KING, BLACK_KING)
        dirs = DIRECTIONS if is_king else fwd

        jumps = []
        for dr, dc in dirs:
            mr, mc = r + dr, c + dc
            nr, nc = r + 2 * dr, c + 2 * dc
            if (
                0 <= nr < BOARD_SIZE
                and 0 <= nc < BOARD_SIZE
                and self.board[mr, mc] in opp
                and self.board[nr, nc] == EMPTY
            ):
                jumps.append(self._encode_action(r, c, 2 * dr, 2 * dc, True))
        return jumps

    def _get_action_mask(self, agent):
        """Binary mask over the full action space (1 = legal)."""
        mask = np.zeros(ACTION_SIZE, dtype=np.int8)
        for a in self._get_legal_moves(agent):
            mask[a] = 1
        return mask

    def render(self):
        symbols = {
            EMPTY: ".",
            RED_MAN: "r",
            RED_KING: "R",
            BLACK_MAN: "b",
            BLACK_KING: "B",
        }
        lines = ["  " + " ".join(str(c) for c in range(BOARD_SIZE))]
        for r in range(BOARD_SIZE - 1, -1, -1):
            row_str = f"{r} " + " ".join(
                symbols[self.board[r, c]] for c in range(BOARD_SIZE)
            )
            lines.append(row_str)
        board_str = "\n".join(lines)
        if self.render_mode == "human":
            print(board_str)
            print()
        return board_str

    def close(self):
        pass
