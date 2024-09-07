from typing import Any, NamedTuple

from brax.training import types
from optax import sigmoid_binary_cross_entropy

from brax.training.types import Params
from brax.training.types import PRNGKey
import jax
import jax.numpy as jnp

Transition = types.Transition

# def make_losses(config):
        
#     def alpha_loss(training_state, transitions, key):
#         means, log_stds = actor.apply(training_state.actor_params, transitions.observation)
#         stds = log_stds.exp()
#         x_ts = means + stds * jax.random.normal(key, shape=means.shape, dtype=means.dtype)
#         y_ts = nn.tanh(x_ts)

#         log_prob = jax.scipy.stats.norm.logpdf(x_ts, loc=means, scale=stds)
#         log_prob -= jnp.log((1 - y_ts.pow(2)) + 1e-6)
#         log_prob = log_prob.sum(1)

#         alpha = jnp.exp(training_state.alpha)
#         alpha_loss = alpha * jnp.mean(jax.lax.stop_gradient(-log_prob - target_entropy))
#         return jnp.mean(alpha_loss)

#     def actor_loss(training_state, alpha, transitions, key):
#         obs = transitions.observation           # expected_shape = batch_size, obs_size + goal_size
#         state = obs[:, :config.obs_dim]
#         future_state = transitions.extras["future_state"]
#         goal = future_state[:, config.goal_start_idx : config.goal_end_idx]
#         observation = jnp.concatenate([state, goal], axis=1)

#         means, log_stds = actor.apply(training_state.actor_params, observation)
#         stds = log_stds.exp()
#         x_ts = means + stds * jax.random.normal(key, shape=means.shape, dtype=means.dtype)
#         action = nn.tanh(x_ts)
#         log_prob = jax.scipy.stats.norm.logpdf(x_ts, loc=means, scale=stds)
#         log_prob -= jnp.log((1 - action.pow(2)) + 1e-6)
#         log_prob = log_prob.sum(-1)           # dimension = B

#         sa_encoder_params, g_encoder_params = (
#             training_state.critic_params["sa_encoder"],
#             training_state.critic_params["g_encoder"],
#         )
#         sa_repr = sa_encoder.apply(
#             sa_encoder_params,
#             jnp.concatenate([state, action], axis=-1),
#         )
#         g_repr = g_encoder.apply(g_encoder_params, goal)
#         qf_pi = -jnp.sqrt(jnp.sum((sa_repr - g_repr) ** 2, axis=-1))

#         actor_loss = jnp.mean( alpha * log_prob - (qf_pi) )
#         return actor_loss
    
#     def critic_loss(training_state, transitions, key):
#         sa_encoder_params, g_encoder_params, c_target = training_state.critic_params["sa_encoder"], critic_params["g_encoder"], critic_params["c"]
        
#         obs = transitions.observation[:, :config.obs_dim]
#         action = transitions.action
        
#         sa_repr = sa_encoder.apply(sa_encoder_params, jnp.concatenate([obs, action], axis=-1))
#         g_repr = g_encoder.apply(g_encoder_params, transitions.observation[:, config.obs_dim:])
        
#         # InfoNCE
#         logits = -jnp.sqrt(jnp.sum((sa_repr[:, None, :] - g_repr[None, :, :]) ** 2, axis=-1)) #shape = BxB

#         l_align, l_unif = logits, -jax.nn.logsumexp(logits, axis=1, keepdims=True)
#         critic_loss = -jnp.mean(jnp.diag(l_align + l_unif))

#         # equivalent but simpler:
#         # critic_loss = -jnp.mean(jnp.diag(logits) - jax.nn.logsumexp(logits, axis=1))

#         # logsumexp regularisation
#         logsumexp = jax.nn.logsumexp(logits + 1e-6, axis=1)
#         critic_loss += args.logsumexp_penalty_coeff * jnp.mean(logsumexp**2)
#         return critic_loss
    
#     return alpha_loss, actor_loss, critic_loss