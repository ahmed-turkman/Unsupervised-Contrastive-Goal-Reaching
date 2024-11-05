import os
import jax
import flax
import tyro
import time
import optax
import wandb
import pickle
import random
import wandb_osh
import numpy as np
import jax.numpy as jnp
import flax.linen as nn

from etils import epath
from dataclasses import dataclass
from typing import NamedTuple, Any
from wandb_osh.hooks import TriggerWandbSyncHook
from flax.training.train_state import TrainState
from flax.linen.initializers import variance_scaling

from evaluator import CrlEvaluator
from envs.wrappers import EpisodeWrapper, VmapWrapper, AutoResetWrapper

@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    track: bool = False
    wandb_project_name: str = "exploration"
    wandb_entity: str = 'raj19'
    wandb_mode: str = 'online'
    wandb_dir: str = '.'
    wandb_group: str = '.'
    capture_video: bool = False
    checkpoint: bool = False

    #environment specific arguments
    env_id: str = "ant"
    episode_length: int = 1000
    # to be filled in runtime
    obs_dim: int = 0
    goal_start_idx: int = 0
    goal_end_idx: int = 0

    # Algorithm specific arguments
    total_env_steps: int = 500000000
    num_envs: int = 1024
    num_eval_envs: int = 128
    num_evals: int = 50

    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    batch_size: int = 1024
    rep_size: int = 64
    gamma: float = 0.99
    logsumexp_penalty_coeff: float = 0.1
    small_networks: bool = False

    # to be filled in runtime
    num_iterations: int = 0
    num_train_steps_per_iteration: int = 0
    update_to_data: int = 0

@flax.struct.dataclass
class TrainingState:
    """Contains training state for the learner"""
    env_steps: jnp.ndarray
    gradient_steps: jnp.ndarray
    actor_state: TrainState
    critic_state: TrainState
    alpha_state: TrainState
    commanded_goals: jnp.ndarray

class Transition(NamedTuple):
    """Container for a transition"""
    observation: jnp.ndarray
    action: jnp.ndarray
    extras: jnp.ndarray = ()

class TrainData(NamedTuple):
    """Container for a transition"""
    states: jnp.ndarray
    actions: jnp.ndarray
    goals: jnp.ndarray

def load_params(path: str):
    with epath.Path(path).open('rb') as fin:
        buf = fin.read()
    return pickle.loads(buf)

def save_params(path: str, params: Any):
    """Saves parameters in flax format."""
    with epath.Path(path).open('wb') as fout:
        fout.write(pickle.dumps(params))

if __name__ == "__main__":

    args = tyro.cli(Args)

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"

    if args.track:

        if args.wandb_group ==  '.':
            args.wandb_group = 'normal'
            
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            mode=args.wandb_mode,
            group=args.wandb_group,
            dir=args.wandb_dir,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )

        if args.wandb_mode == 'offline':
            wandb_osh.set_log_level("ERROR")
            trigger_sync = TriggerWandbSyncHook()
        
    if args.checkpoint:
        from pathlib import Path
        save_path = Path(args.wandb_dir) / Path(run_name)
        os.mkdir(path=save_path)
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    key = jax.random.PRNGKey(args.seed)
    key, buffer_key, env_key, eval_env_key, actor_key, sa_key, g_key = jax.random.split(key, 7)
    
    # Environment setup
    if args.env_id == "ant":
        from envs.ant import Ant
        env = Ant(
            backend="spring",
            exclude_current_positions_from_observation=False,
            terminate_when_unhealthy=False,
        )

        args.obs_dim = 29
        args.goal_start_idx = 0
        args.goal_end_idx = 2

        args.episode_length = 250

    elif args.env_id == "humanoid_standup":
        from envs.humanoid_standup import HumanoidStandup

        env=HumanoidStandup(backend="spring")

        args.obs_dim = 244
        args.goal_start_idx = 0
        args.goal_end_idx = 1

        args.episode_length = 250
    
    elif args.env_id == "humanoid":
        from envs.humanoid import Humanoid

        env=Humanoid(backend="spring", terminate_when_unhealthy=False)

        args.obs_dim = 268
        args.goal_start_idx = 0
        args.goal_end_idx = 3

        args.episode_length = 250

    elif args.env_id == "humanoid_easy":
        from envs.humanoid_easy import HumanoidEasy

        env=HumanoidEasy(backend="spring", terminate_when_unhealthy=False)

        args.obs_dim = 268
        args.goal_start_idx = 0
        args.goal_end_idx = 3

        args.episode_length = 250

    elif "maze" in args.env_id and "humanoid" in args.env_id:
        from envs.humanoid_maze import HumanoidMaze
        
        env=HumanoidMaze(backend="spring",  maze_layout_name=args.env_id[9:], terminate_when_unhealthy=False)
        
        args.obs_dim = 268
        args.goal_start_idx = 0
        args.goal_end_idx = 3

    elif args.env_id == "arm_reach":
        from envs.manipulation.arm_reach import ArmReach

        env=ArmReach(backend="mjx")

        args.obs_dim = 13
        args.goal_start_idx = 7
        args.goal_end_idx = 10
        
        args.episode_length = 50
    
    elif args.env_id == "arm_push_hard":
        from envs.manipulation.arm_push_hard import ArmPushHard

        env=ArmPushHard(backend="mjx")

        args.obs_dim = 17
        args.goal_start_idx = 0
        args.goal_end_idx = 3
        
        args.episode_length = 80
    
    elif args.env_id == "arm_binpick_hard":
        from envs.manipulation.arm_binpick_hard import ArmBinpickHard

        env=ArmBinpickHard(backend="mjx")

        args.obs_dim = 17
        args.goal_start_idx = 0
        args.goal_end_idx = 3
        
        args.episode_length = 80

    else:
        raise NotImplementedError
    
    args.num_iterations = 1 + args.total_env_steps // ( (args.episode_length - 1) * args.num_envs)
    args.num_train_steps_per_iteration = ( (args.episode_length - 1) * args.num_envs) // (args.batch_size)
    args.update_to_data = ((args.episode_length - 1) * args.num_envs ) // args.num_train_steps_per_iteration
    eval_every_iters = np.ceil( (args.num_iterations / args.num_evals) )
    
    print("=" * 60)
    print("number of iterations: " + str(args.num_iterations))
    print("number of training steps iterations: " + str(args.num_train_steps_per_iteration))
    print("update_to_data: " + str(args.update_to_data))
    print("eval after every: " + str(eval_every_iters) + " iterations.")
    print("=" * 60)

    env = EpisodeWrapper(env, args.episode_length, action_repeat=1)
    env = VmapWrapper(env)
    env = AutoResetWrapper(env)

    obs_size = env.observation_size
    action_size = env.action_size
    env_keys = jax.random.split(env_key, args.num_envs)
    env.step = jax.jit(env.step)
    env.reset = jax.jit(env.reset)
    env_state = env.reset(env_keys)

    if args.small_networks:
        from models import small_Actor as Actor, small_SA_encoder as SA_encoder, small_G_encoder as G_encoder
    else:
        from models import Actor, SA_encoder, G_encoder

    # Network setup
    # Actor
    actor = Actor(action_size=action_size)
    actor_state = TrainState.create(
        apply_fn=actor.apply,
        params=actor.init(actor_key, np.ones([1, args.obs_dim]), np.ones([1, args.rep_size])),
        tx=optax.adam(learning_rate=args.actor_lr)
    )

    # Critic
    sa_encoder = SA_encoder(rep_size=args.rep_size)
    sa_encoder_params = sa_encoder.init(sa_key, np.ones([1, args.obs_dim]), np.ones([1, action_size]))
    g_encoder = G_encoder(rep_size=args.rep_size)
    g_encoder_params = g_encoder.init(g_key, np.ones([1, args.goal_end_idx - args.goal_start_idx]))

    critic_state = TrainState.create(
        apply_fn=None,
        params={"sa_encoder": sa_encoder_params, "g_encoder": g_encoder_params},
        tx=optax.adam(learning_rate=args.critic_lr),
    )

    # Entropy coefficient
    target_entropy = -0.5 * action_size
    log_alpha = jnp.asarray(0.0, dtype=jnp.float32)
    alpha_state = TrainState.create(
        apply_fn=None,
        params={"log_alpha": log_alpha},
        tx=optax.adam(learning_rate=args.alpha_lr),
    )

    actor.apply = jax.jit(actor.apply)
    sa_encoder.apply = jax.jit(sa_encoder.apply)
    g_encoder.apply = jax.jit(g_encoder.apply)
    
    # Trainstate
    training_state = TrainingState(
        env_steps=jnp.zeros(()),
        gradient_steps=jnp.zeros(()),
        actor_state=actor_state,
        critic_state=critic_state,
        alpha_state=alpha_state,
        commanded_goals=jnp.zeros((args.num_envs, args.rep_size)),
    )

    def deterministic_actor_step(training_state, env, env_state, extra_fields):
        obs = env_state.obs
        state = obs[:, :args.obs_dim]
        goal = obs[:, args.obs_dim:]
        g_repr = g_encoder.apply(training_state.critic_state.params["g_encoder"], goal)
        
        means, _ = actor_state.apply_fn(training_state.actor_state.params, state, g_repr)
        actions = nn.tanh( means )

        nstate = env.step(env_state, actions)
        state_extras = {x: nstate.info[x] for x in extra_fields}
        return nstate, Transition(
                            observation=env_state.obs,
                            action=actions,
                            extras={'state_extras': state_extras}
                        )

    def actor_step(training_state, env, env_state, key, extra_fields):
        # g_encoder_params = training_state.critic_state.params["g_encoder"]
        
        obs = env_state.obs
        state = obs[:, :args.obs_dim]
        # goal = obs[:, args.obs_dim:]
        # g_repr = g_encoder.apply(g_encoder_params, goal)
        g_repr = training_state.commanded_goals

        means, log_stds = actor.apply(training_state.actor_state.params, state, g_repr)
        stds = jnp.exp(log_stds)
        actions = nn.tanh( means + stds * jax.random.normal(key, shape=means.shape, dtype=means.dtype) )

        nstate = env.step(env_state, actions)
        state_extras = {x: nstate.info[x] for x in extra_fields}
        
        return training_state, nstate, Transition(
                                            observation=env_state.obs,
                                            action=actions,
                                            extras={"state_extras": state_extras},
                                        )

    @jax.jit
    def rollout_policy(training_state, env_state, key):
        @jax.jit
        def f(carry, unused_t):
            training_state, env_state, current_key = carry
            current_key, next_key = jax.random.split(current_key)
            training_state, env_state, transition = actor_step(training_state, env, env_state, current_key, extra_fields=("seed",))
            return (training_state, env_state, next_key), transition

        (training_state, env_state, _), data = jax.lax.scan(f, (training_state, env_state, key), (), length=args.episode_length)
        training_state = training_state.replace(
            env_steps=training_state.env_steps + args.num_envs * args.episode_length,
        )
        return training_state, env_state, data
    
    @jax.jit
    def update_actor_and_alpha(train_data, training_state, key):
        def actor_loss(actor_params, critic_params, log_alpha, train_data, key):
            state = train_data.states
            goal = train_data.goals
            sa_encoder_params, g_encoder_params = jax.lax.stop_gradient(critic_params["sa_encoder"]), jax.lax.stop_gradient(critic_params["g_encoder"])
            
            g_repr = g_encoder.apply(g_encoder_params, goal)

            means, log_stds = actor.apply(actor_params, state, g_repr)
            stds = jnp.exp(log_stds)
            x_ts = means + stds * jax.random.normal(key, shape=means.shape, dtype=means.dtype)
            action = nn.tanh(x_ts)
            log_prob = jax.scipy.stats.norm.logpdf(x_ts, loc=means, scale=stds)
            log_prob -= jnp.log((1 - jnp.square(action)) + 1e-6)
            log_prob = log_prob.sum(-1)           # dimension = B

            sa_repr = sa_encoder.apply(sa_encoder_params, state, action)
            qf_pi = -jnp.sqrt(jnp.sum((sa_repr - g_repr) ** 2, axis=-1))

            actor_loss = jnp.mean( jnp.exp(log_alpha) * log_prob - (qf_pi) )

            return actor_loss, log_prob

        def alpha_loss(alpha_params, log_prob):
            alpha = jnp.exp(alpha_params["log_alpha"])
            alpha_loss = alpha * jnp.mean(jax.lax.stop_gradient(-log_prob - target_entropy))
            return jnp.mean(alpha_loss)
        
        (actorloss, log_prob), actor_grad = jax.value_and_grad(actor_loss, has_aux=True)(training_state.actor_state.params, training_state.critic_state.params, training_state.alpha_state.params['log_alpha'], train_data, key)
        new_actor_state = training_state.actor_state.apply_gradients(grads=actor_grad)

        alphaloss, alpha_grad = jax.value_and_grad(alpha_loss)(training_state.alpha_state.params, log_prob)
        new_alpha_state = training_state.alpha_state.apply_gradients(grads=alpha_grad)

        training_state = training_state.replace(actor_state=new_actor_state, alpha_state=new_alpha_state)

        metrics = {
            "sample_entropy": -log_prob,
            "actor_loss": actorloss,
            "alpha_aloss": alphaloss,   
            "log_alpha": training_state.alpha_state.params["log_alpha"],
        }

        return training_state, metrics
    
    @jax.jit
    def update_critic(train_data, training_state, key):
        def critic_loss(critic_params, train_data, key):
            sa_encoder_params, g_encoder_params = critic_params["sa_encoder"], critic_params["g_encoder"]
            
            state = train_data.states
            action = train_data.actions
            goal = train_data.goals
            
            sa_repr = sa_encoder.apply(sa_encoder_params, state, action)
            g_repr = g_encoder.apply(g_encoder_params, goal)
            
            # InfoNCE
            logits = -jnp.sqrt(jnp.sum((sa_repr[:, None, :] - g_repr[None, :, :]) ** 2, axis=-1)) #shape = BxB

            critic_loss = -jnp.mean(jnp.diag(logits) - jax.nn.logsumexp(logits, axis=1))

            # logsumexp regularisation
            logsumexp = jax.nn.logsumexp(logits + 1e-6, axis=1)
            critic_loss += args.logsumexp_penalty_coeff * jnp.mean(logsumexp**2)

            I = jnp.eye(logits.shape[0])
            correct = jnp.argmax(logits, axis=1) == jnp.argmax(I, axis=1)
            logits_pos = jnp.sum(logits * I) / jnp.sum(I)
            logits_neg = jnp.sum(logits * (1 - I)) / jnp.sum(1 - I)

            return critic_loss, (logsumexp, correct, logits_pos, logits_neg)
            
        (loss, (logsumexp, correct, logits_pos, logits_neg)), grad = jax.value_and_grad(critic_loss, has_aux=True)(training_state.critic_state.params, train_data, key)
        new_critic_state = training_state.critic_state.apply_gradients(grads=grad)
        training_state = training_state.replace(critic_state = new_critic_state)

        metrics = {
            "categorical_accuracy": jnp.mean(correct),
            "logits_pos": logits_pos,
            "logits_neg": logits_neg,
            "logsumexp": logsumexp.mean(),
            "critic_loss": loss,
        }

        return training_state, metrics
    
    @jax.jit
    def sgd_step(carry, train_data):
        training_state, key = carry
        key, critic_key, actor_key = jax.random.split(key, 3)

        training_state, actor_metrics = update_actor_and_alpha(train_data, training_state, actor_key)

        training_state, critic_metrics = update_critic(train_data, training_state, critic_key)

        training_state = training_state.replace(gradient_steps = training_state.gradient_steps + 1)

        metrics = {}
        metrics.update(actor_metrics)
        metrics.update(critic_metrics)
        
        return (training_state, key,), metrics
    

    @jax.jit
    def get_worst_best_goal(carry, unused_t):
        train_data, key = carry 
        random_sa_key, random_g_key, key = jax.random.split(key, 3)

        rsa_idxes = jax.random.randint(random_sa_key, shape=(1024,), minval=0, maxval=args.num_envs * (args.episode_length - 1))
        rg_idxes = jax.random.randint(random_g_key, shape=(1024,), minval=0, maxval=args.num_envs * (args.episode_length - 1))

        rs, ra = train_data.states[rsa_idxes], train_data.actions[rsa_idxes]
        rg = train_data.goals[rg_idxes]

        sa_encoder_params, g_encoder_params = jax.lax.stop_gradient(training_state.critic_state.params["sa_encoder"]), jax.lax.stop_gradient(training_state.critic_state.params["g_encoder"])
        random_sa_repr = sa_encoder.apply(sa_encoder_params, rs, ra)
        random_g_repr = g_encoder.apply(g_encoder_params, rg)            
        logits = -jnp.sqrt(jnp.sum((random_sa_repr[:, None, :] - random_g_repr[None, :, :]) ** 2, axis=-1))
        return (train_data, key), random_g_repr[ jnp.argmin( jax.nn.logsumexp(logits + 1e-6, axis=0) ) ]
            
    @jax.jit
    def training_step(training_state, env_state, data, key):
        training_key, sample_key, shuffle_key, command_goal_key = jax.random.split(key, 4)
        sample_batch_keys = jax.random.split(sample_key, data.observation.shape[1])

        train_data = jax.vmap( prepare_training_data, in_axes=(1, 0) )(data, sample_batch_keys)
        
        train_data = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (-1,) + x.shape[2:], order="F"),
            train_data,
        )
        permutation = jax.random.permutation(shuffle_key, len(train_data.states))
        train_data = jax.tree_util.tree_map(lambda x: x[permutation], train_data)

        train_data = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (args.num_train_steps_per_iteration, args.batch_size) + x.shape[1:]),
            train_data,
        )

        (training_state, _,), metrics = jax.lax.scan(sgd_step, (training_state, training_key), train_data)

        train_data = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (-1,) + x.shape[2:], order="F"),
            train_data,
        )

        (train_data, _), explore_goal_reps = jax.lax.scan(get_worst_best_goal, (train_data, command_goal_key), (), length=args.num_envs)

        training_state = training_state.replace(
            commanded_goals=explore_goal_reps,
        )

        return training_state, env_state, metrics
    
    @jax.jit
    def prepare_training_data(transition, sample_key):
        gamma, obs_dim, goal_start_idx, goal_end_idx = args.gamma, args.obs_dim, args.goal_start_idx, args.goal_end_idx

        seq_len = transition.observation.shape[0]       # epsode_len, -1 
        arrangement = jnp.arange(seq_len)
        is_future_mask = jnp.array(arrangement[:, None] < arrangement[None], dtype=jnp.float32)
        discount = gamma ** jnp.array(arrangement[None] - arrangement[:, None], dtype=jnp.float32)        
        probs = is_future_mask * discount
        probs = probs + jnp.eye(seq_len) * 1e-5
        
        goal_index = jax.random.categorical(sample_key, jnp.log(probs))
        goal = jnp.take(transition.observation, goal_index[:-1], axis=0)[:, goal_start_idx : goal_end_idx] 
        state = transition.observation[:-1, : obs_dim]

        return TrainData(
                    states=state,
                    actions=transition.action[:-1],
                    goals=goal,
                )

    '''Setting up evaluator'''
    evaluator = CrlEvaluator(
        deterministic_actor_step,
        env,
        num_eval_envs=args.num_eval_envs,
        episode_length=args.episode_length,
        key=eval_env_key,
    )

    # To-do: write a fully jitted training loop in between evaluations
    # To-do: remove unnecessary @jits
    # To-do: clean up the prepare_training_data function
    training_walltime = 0
    print('starting training....')
    for iteration in range(1, args.num_iterations + 1):
        
        t = time.time()

        key, iteration_key, training_key = jax.random.split(key, 3)
        training_state, env_state, data = rollout_policy(
            training_state, env_state, iteration_key
        )

        training_state, env_state, metrics = training_step(
            training_state, env_state, data, training_key
        )
        metrics = jax.tree_util.tree_map(jnp.mean, metrics)
        metrics = jax.tree_util.tree_map(lambda x: x.block_until_ready(), metrics)

        epoch_training_time = time.time() - t
        training_walltime += epoch_training_time

        sps = (args.num_envs * (args.episode_length - 1)) / epoch_training_time
        metrics = {
            "training/sps": sps,
            "training/walltime": training_walltime,
            "training/envsteps": training_state.env_steps.item(),
            **{f"training/{name}": value for name, value in metrics.items()},
        }

        print(metrics)

        if iteration % eval_every_iters == 0:
            metrics = evaluator.run_evaluation(training_state, metrics)
            print(metrics)

            if args.checkpoint:
                # Save current policy and critic params.
                params = (training_state.alpha_state.params, training_state.actor_state.params, training_state.critic_state.params)
                path = f"{save_path}/step_{int(training_state.env_steps)}.pkl"
                save_params(path, params)
        
        if args.track:
            wandb.log(metrics, step=iteration)

            if args.wandb_mode == 'offline':
                trigger_sync()