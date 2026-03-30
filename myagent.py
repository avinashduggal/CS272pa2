import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

OBS_DIM = 6 * 6 * 4
ACTION_DIM = 6 * 6 * 8


class ActorCriticNetwork(nn.Module):
    """Shared MLP backbone with separate policy (actor) and value (critic) heads."""

    def __init__(self, obs_dim=OBS_DIM, action_dim=ACTION_DIM, hidden_dim=128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, obs, action_mask=None):
        """Compute policy probabilities and state value.

        Args:
            obs:         (batch, obs_dim) float tensor.
            action_mask: (batch, action_dim) float tensor; 1 = legal, 0 = illegal.

        Returns:
            probs: (batch, action_dim) probability distribution over actions.
            value: (batch,) estimated state values.
        """
        features = self.shared(obs)
        logits = self.actor(features)
        if action_mask is not None:
            logits = logits.masked_fill(action_mask == 0, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        value = self.critic(features).squeeze(-1)
        return probs, value


class ActorCriticAgent:
    """Actor-Critic agent that learns from self-play trajectories.
    Uses a single shared network.  The actor head outputs a masked policy over
    legal actions and the critic head estimates the value of the current state.
    """

    def __init__(self, lr=1e-3, gamma=1.0, entropy_coef=0.01, value_coef=0.5):
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef

        self.network = ActorCriticNetwork()
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=lr)

    def get_action(self, observation):
        """Sample an action from the policy given a raw environment observation.

        Args:
            observation: dict with "observation" (6,6,4 int8 array)
                         and "action_mask" (288 int8 array).

        Returns:
            action (int): selected action index.
        """
        board = torch.FloatTensor(observation["observation"].flatten()).unsqueeze(0)
        mask = torch.FloatTensor(observation["action_mask"].astype(np.float32)).unsqueeze(0)

        with torch.no_grad():
            probs, _ = self.network(board, mask)

        dist = Categorical(probs.squeeze(0))
        return dist.sample().item()

    def update(self, obs_list, mask_list, action_list, final_reward):
        """Run one gradient step on a single-trajectory batch.

        With gamma=1.0 and only a terminal reward, the discounted return for
        every time-step equals the final game outcome.  The critic baseline
        reduces variance so the policy gradient is meaningful.

        Args:
            obs_list:     list of flattened float32 observation arrays.
            mask_list:    list of float32 action-mask arrays.
            action_list:  list of int actions taken.
            final_reward: +1 (win), -1 (loss), or 0 (draw).

        Returns:
            (actor_loss, critic_loss) as Python floats.
        """
        if not obs_list:
            return 0.0, 0.0

        n = len(obs_list)

        rewards = np.zeros(n, dtype=np.float32)
        rewards[-1] = final_reward
        returns = np.empty(n, dtype=np.float32)
        running = 0.0
        for i in range(n - 1, -1, -1):
            running = rewards[i] + self.gamma * running
            returns[i] = running

        obs_t = torch.FloatTensor(np.array(obs_list))
        mask_t = torch.FloatTensor(np.array(mask_list))
        act_t = torch.LongTensor(action_list)
        ret_t = torch.FloatTensor(returns)

        probs, values = self.network(obs_t, mask_t)
        dist = Categorical(probs)
        log_probs = dist.log_prob(act_t)
        entropy = dist.entropy()

        advantages = ret_t - values.detach()
        actor_loss = -(log_probs * advantages).mean()
        critic_loss = F.mse_loss(values, ret_t)
        entropy_bonus = entropy.mean()

        loss = (
            actor_loss
            + self.value_coef * critic_loss
            - self.entropy_coef * entropy_bonus
        )

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)
        self.optimizer.step()

        return actor_loss.item(), critic_loss.item()

    def save(self, path="model.pt"):
        torch.save(self.network.state_dict(), path)

    def load(self, path="model.pt"):
        self.network.load_state_dict(
            torch.load(path, weights_only=True)
        )
