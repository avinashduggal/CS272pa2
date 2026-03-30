# 6x6 Checkers

A two-player 6x6 Checkers game implemented as a
[PettingZoo](https://pettingzoo.farama.org/) AEC environment.

| Property            | Value                          |
|---------------------|--------------------------------|
| Import              | `from mycheckersenv import env`|
| Actions             | Discrete                       |
| Agents              | `["player_0", "player_1"]`     |
| API type            | AEC                            |
| Observation shape   | `(6, 6, 4)`                    |
| Action shape        | `Discrete(288)`                |

## Environment Description

Two agents (`player_0` = red, `player_1` = black) take turns moving
pieces diagonally on a 6x6 board.  Each player starts with 6 pieces
placed on the dark squares of their first two rows.

**Rules:**

- Men move one square diagonally forward.
- Captures are performed by jumping over an adjacent opponent piece
  to an empty square beyond it.
- Multi-jumps: after a capture, if the same piece can capture again it
  must continue jumping.
- A man that reaches the opponent's back row is promoted to a king.
  Promotion ends the turn (no further jumps that turn).
- Kings may move and jump in all four diagonal directions.

## Observation Space

Each agent receives a dictionary:

```python
{
    "observation": Box(low=0, high=1, shape=(6, 6, 4), dtype=int8),
    "action_mask": Box(low=0, high=1, shape=(288,),    dtype=int8),
}
```

The four observation channels encode the board from the current
agent's perspective:

| Channel | Meaning                     |
|---------|-----------------------------|
| 0       | Current player's men        |
| 1       | Current player's kings      |
| 2       | Opponent's men              |
| 3       | Opponent's kings            |

The `action_mask` is a binary vector; `1` marks legal actions.

## Action Space

`Discrete(288)` encoded as `square * 8 + direction`:

- **Square** (0-35): `row * 6 + col`, the source position of the moving
  piece.
- **Direction** (0-7):

| Index | Type | Delta (row, col) |
|-------|------|-------------------|
| 0     | step | (+1, +1)          |
| 1     | step | (+1, -1)          |
| 2     | step | (-1, +1)          |
| 3     | step | (-1, -1)          |
| 4     | jump | (+2, +2)          |
| 5     | jump | (+2, -2)          |
| 6     | jump | (-2, +2)          |
| 7     | jump | (-2, -2)          |

When captures are available, only capture actions appear in the mask
(mandatory capture rule).

## Rewards

| Event                                              | Reward |
|----------------------------------------------------|--------|
| Win (all opponent pieces captured *or* opponent blocked) | +1     |
| Loss                                               | -1     |
| Draw (200-move limit reached)                      | 0      |
| All other steps                                    | 0      |

## Termination Conditions

- **Termination**: one player captures all opponent pieces, or the
  opponent has no legal moves on their turn.
- **Truncation**: the game reaches 200 total moves without a winner,
  resulting in a draw.

## Version History

- **v0** -- Initial release.

## Usage

### AEC

```python
from mycheckersenv import env

env = env(render_mode="human")
env.reset(seed=42)

for agent in env.agent_iter():
    observation, reward, termination, truncation, info = env.last()

    if termination or truncation:
        action = None
    else:
        mask = observation["action_mask"]
        # this is where you would insert your policy
        action = env.action_space(agent).sample(mask)

    env.step(action)
env.close()
```

## API

```
class mycheckersenv.env(render_mode=None)
```

```
class mycheckersenv.raw_env(render_mode: str | None = None)
```

**`action_space(agent)`**

Takes in agent and returns the action space for that agent.

MUST return the same value for the same agent name.

Default implementation is to return the action_spaces dict.

**`close()`**

Closes any resources that should be released.

Closes the rendering window, subprocesses, network connections, or any other resources that should be released.

**`observation_space(agent)`**

Takes in agent and returns the observation space for that agent.

MUST return the same value for the same agent name.

Default implementation is to return the observation_spaces dict.

**`observe(agent)`**

Returns the observation an agent currently can make.

`last()` calls this function.

**`render()`**

Renders the environment as specified by `self.render_mode`.

Render mode can be `human` to display the board to the terminal, or `ansi` which returns the board as a string.

**`reset(seed=None, options=None)`**

Resets the environment to a starting state.

**`step(action)`**

Accepts and executes the action of the current `agent_selection` in the environment.

Automatically switches control to the next agent.
# CS272pa2
