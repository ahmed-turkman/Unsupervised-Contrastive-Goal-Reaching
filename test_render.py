
import jax
import os
import wandb
import wandb_osh
import jax,numpy as jnp
import mediapy as media
from wandb_osh.hooks import TriggerWandbSyncHook

from envs.ant import Ant
from collections import namedtuple
from brax.io import html
from brax import envs
from IPython.core.display import display, HTML

wandb.init(
    project='exploration',
    entity='raj19',
    # mode='offline'
)

# wandb_osh.set_log_level("ERROR")
# trigger_sync = TriggerWandbSyncHook()


Config = namedtuple(
            "Config",
            "discount obs_dim goal_start_idx goal_end_idx unroll_length episode_length",
        )

# from envs.ant import Ant
# env = Ant(
#     backend="spring",
#     exclude_current_positions_from_observation=False,
#     terminate_when_unhealthy=True,
# )
#
# config = Config(
#     discount=0.99,
#     obs_dim=29,
#     goal_start_idx=0,
#     goal_end_idx=2,
#     unroll_length=62,
#     episode_length=1000,
# )

from envs.ant_maze import AntMaze
env = AntMaze(
            backend="spring",
            exclude_current_positions_from_observation=False,
            terminate_when_unhealthy=True,
            maze_layout_name='u_maze'
        )

config = Config(
            discount=0.99,
            obs_dim=29,
            goal_start_idx=0,
            goal_end_idx=2,
            unroll_length=62,
            episode_length=1000,
        )

action = jnp.zeros(shape=(env.action_size,))
jit_env_reset = jax.jit(env.reset)
jit_env_step = jax.jit(env.step)

import pickle
from etils import epath
def load_params(path: str):
    with epath.Path(path).open('rb') as fin:
        buf = fin.read()
    return pickle.loads(buf)

params = load_params('/home/rg9360/exploration/step_300107776.pkl')

from train_crl_jax_brax import Actor
actor = Actor(action_size=env.action_size)
actor.apply = jax.jit(actor.apply)

rollout = []
rng = jax.random.PRNGKey(seed=1)
state = jit_env_reset(rng=rng)

for i in range(5000):
    rollout.append(state.pipeline_state)
    mean, _ = actor.apply(params[1], state.obs)
    action = jax.nn.tanh( mean )
    state = jit_env_step(state, action)
    if i % 1000 == 0:
        state = jit_env_reset(rng=rng)

url = html.render(env.sys.replace(dt=env.dt), rollout, height=1024)
with open(os.path.join('/home/rg9360/exploration', f"render.html"), "w") as file:
    file.write(url)
wandb.log({"render": wandb.Html(url)})
# trigger_sync()
