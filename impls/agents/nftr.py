from typing import Any

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import ml_collections
import optax
from utils.encoders import GCEncoder, encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import (
    MLP,
    GCActor,
    GCDiscreteActor,
    GCValue,
    Identity,
    LengthNormalize,
    ConditionalRealNVPPrior,
    GCMRNValue,
)


def standard_normal_logprob(x: jnp.ndarray) -> jnp.ndarray:
    """Log-density of standard Normal N(0,I) for last dimension."""
    return -0.5 * (x**2 + jnp.log(2 * jnp.pi)).sum(axis=-1)


class NFTRAgent(flax.struct.PyTreeNode):
    """NFTR agent for offline goal-conditioned RL.
    A conditional RealNVP models high-level subgoal representations.
    An MRN distance head supplies triangle slack for reweighting the
    high-level advantage-weighted likelihood. A goal-conditioned value
    ensemble and low-level actor complete the hierarchy.
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def expectile_loss(adv, diff, expectile):
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**2)

    def _prepare_inputs(self, observations, goals):
        """Ensure observations/goals are at least 2D for NF and actors.

        Returns:
            observations_2d, goals_2d, squeeze: squeeze=True if original inputs were 1D.
        """
        squeeze = False
        if observations.ndim == 1:
            observations = observations[None, ...]
            squeeze = True
        if goals is None:
            goals = observations
        elif goals.ndim == 1:
            goals = goals[None, ...]
        return observations, goals, squeeze

    # ------------------------  Value learning  ------------------------
    def value_loss(self, batch, grad_params):
        """Compute the IQL-style expectile loss for the goal-conditioned value ensemble."""
        (next_v1_t, next_v2_t) = self.network.select('target_value')(batch['next_observations'], batch['value_goals'])
        next_v_t = jnp.minimum(next_v1_t, next_v2_t)
        q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v_t

        (v1_t, v2_t) = self.network.select('target_value')(batch['observations'], batch['value_goals'])
        v_t = (v1_t + v2_t) / 2
        adv = q - v_t

        q1 = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v1_t
        q2 = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v2_t
        (v1, v2) = self.network.select('value')(batch['observations'], batch['value_goals'], params=grad_params)
        v = (v1 + v2) / 2

        value_loss1 = self.expectile_loss(adv, q1 - v1, self.config['expectile']).mean()
        value_loss2 = self.expectile_loss(adv, q2 - v2, self.config['expectile']).mean()
        value_loss = value_loss1 + value_loss2

        return value_loss, {
            'value_loss': value_loss,
            'v_mean': v.mean(),
            'v_max': v.max(),
            'v_min': v.min(),
        }

    # ------------------------  Low-level actor  ------------------------
    def low_actor_loss(self, batch, grad_params):
        """Compute the low-level actor loss."""
        v1, v2 = self.network.select('value')(batch['observations'], batch['low_actor_goals'])
        nv1, nv2 = self.network.select('value')(batch['next_observations'], batch['low_actor_goals'])
        v = (v1 + v2) / 2
        nv = (nv1 + nv2) / 2
        adv = nv - v

        exp_a = jnp.exp(adv * self.config['low_alpha'])
        exp_a = jnp.minimum(exp_a, 100.0)

        # Compute the goal representations of the subgoals.
        goal_reps = self.network.select('goal_rep')(
            jnp.concatenate([batch['observations'], batch['low_actor_goals']], axis=-1),
            params=grad_params,
        )
        if not self.config['low_actor_rep_grad']:
            # Stop gradients through the goal representations.
            goal_reps = jax.lax.stop_gradient(goal_reps)
        dist = self.network.select('low_actor')(batch['observations'], goal_reps, goal_encoded=True, params=grad_params)
        log_prob = dist.log_prob(batch['actions'])

        actor_loss = -(exp_a * log_prob).mean()

        actor_info = {
            'actor_loss': actor_loss,
            'adv': adv.mean(),
            'bc_log_prob': log_prob.mean(),
        }
        if not self.config['discrete']:
            actor_info.update(
                {
                    'mse': jnp.mean((dist.mode() - batch['actions']) ** 2),
                    'std': jnp.mean(dist.scale_diag),
                }
            )

        return actor_loss, actor_info

    # ------------------------  Distance head ------------------------
    def tmd_distance_loss(self, batch, grad_params):
        """Train the MRN distance head with a two-logit contrastive loss
        and a one-step margin penalty.

        The designated positive goals are batch['value_goals'], which may
        be current, future, or random goals under the dataset configuration.
        Negative goals are obtained by rolling that batch by one position;
        they are not guaranteed to come from different trajectories.

        The current margin term penalizes d(s, g) < m + d(s', g), where m = -log(gamma).
        """

        observations = batch['observations']
        goals_pos = batch['value_goals']

        goals_neg = jnp.roll(goals_pos, shift=1, axis=0)

        d_pos = self.network.select('tmd_value')(observations, goals_pos, params=grad_params)
        d_neg = self.network.select('tmd_value')(observations, goals_neg, params=grad_params)

        logits = jnp.stack([-d_pos, -d_neg], axis=-1)
        log_probs = logits - jax.nn.logsumexp(logits, axis=-1, keepdims=True)
        info_nce_loss = -log_probs[:, 0].mean()

        discount = self.config['discount']
        margin = -jnp.log(discount + 1e-8)
        d_current = self.network.select('tmd_value')(batch['observations'], goals_pos, params=grad_params)
        d_next = self.network.select('tmd_value')(batch['next_observations'], goals_pos, params=grad_params)
        bell_viol = jnp.maximum(0.0, (margin + d_next) - d_current)
        bell_loss = (bell_viol**2).mean()

        bell_weight = self.config.get('tmd_bell_weight', 1.0)
        total_loss = info_nce_loss + bell_weight * bell_loss

        return total_loss, {
            'tmd_loss': total_loss,
            'tmd_info_nce_loss': info_nce_loss,
            'tmd_bell_loss': bell_loss,
            'tmd_d_pos_mean': d_pos.mean(),
            'tmd_d_neg_mean': d_neg.mean(),
        }

    # ------------------------  High-level actor  ------------------------
    def high_actor_loss(self, batch, grad_params):
        """Fit the high-level flow to representations of dataset waypoints.

        The log weight combines the value advantage V(w, g) - V(s, g)
        with a penalty for triangle slack d(s, w) + d(w, g) - d(s, g).
        Value and distance scores are detached from this policy loss.
        """

        observations = batch['observations']
        goals = batch['high_actor_goals']
        targets = batch['high_actor_targets']

        # Environment value advantage: V(w, g) - V(s, g).
        v1_s, v2_s = self.network.select('value')(observations, goals)
        v1_w, v2_w = self.network.select('value')(targets, goals)
        v_s = (v1_s + v2_s) / 2.0
        v_w = (v1_w + v2_w) / 2.0
        adv_env = v_w - v_s

        # Triangle slack: Δ(s,w,g) = ReLU(d(s,w) + d(w,g) - d(s,g)).
        # Stop gradients to treat both value and distance as fixed scorers for policy extraction.
        adv_env_sg = jax.lax.stop_gradient(adv_env)
        d_sg = jax.lax.stop_gradient(self.network.select('tmd_value')(observations, goals))
        d_wg = jax.lax.stop_gradient(self.network.select('tmd_value')(targets, goals))
        d_sw = jax.lax.stop_gradient(self.network.select('tmd_value')(observations, targets))
        slack_raw = d_sw + d_wg - d_sg
        slack = jax.nn.relu(slack_raw)

        # Optional clipping to keep numerics stable.
        slack_clip = float(self.config.get('rwdr_slack_clip', 10.0))
        if slack_clip > 0:
            slack = jnp.minimum(slack, slack_clip)

        # Unnormalized log weight before clipping and batch normalization.
        rwdr_kappa = float(self.config.get('rwdr_kappa', 1.0))
        log_w = self.config['high_alpha'] * adv_env_sg - rwdr_kappa * slack
        exp_a = jnp.exp(log_w)
        exp_a = jnp.minimum(exp_a, 100.0)
        # Optional normalization by batch mean.
        eps_const = 1e-6
        if bool(self.config.get('rwdr_normalize_weights', True)):
            exp_a = exp_a / (jnp.mean(exp_a) + eps_const)
        exp_a = jnp.minimum(exp_a, 100.0)

        target_rep = self.network.select('goal_rep')(
            jnp.concatenate([observations, targets], axis=-1)
        )

        nf_eps, log_det = self.network.select('high_nf')(
            observations,
            goals,
            target_rep,
            'forward',
            params=grad_params,
        )
        log_pi = standard_normal_logprob(nf_eps) + log_det

        actor_loss = -(exp_a * log_pi).mean()

        neg_mask = adv_env_sg < 0.0
        pos_mask = 1.0 - neg_mask.astype(adv_env_sg.dtype)
        w_neg_mean = jnp.sum(exp_a * neg_mask) / (jnp.sum(neg_mask) + eps_const)
        w_pos_mean = jnp.sum(exp_a * pos_mask) / (jnp.sum(pos_mask) + eps_const)

        return actor_loss, {
            'actor_loss': actor_loss,
            'adv_env_mean': adv_env_sg.mean(),
            'adv_env_std': jnp.std(adv_env_sg),
            'd_sg_mean': d_sg.mean(),
            'd_wg_mean': d_wg.mean(),
            'd_sw_mean': d_sw.mean(),
            'slack_mean': slack.mean(),
            'slack_max': slack.max(),
            'slack_raw_mean': slack_raw.mean(),
            'log_w_mean': log_w.mean(),
            'weight_mean': exp_a.mean(),
            'weight_neg_mean': w_neg_mean,
            'weight_pos_mean': w_pos_mean,
            # Distance-progress diagnostics do not affect the policy weight.
            'adv_tmd_mean': (d_sg - d_wg).mean(),
            'adv_tmd_pos_frac': jnp.mean(((d_sg - d_wg) > 0.0).astype(adv_env_sg.dtype)),
            'bc_log_prob': log_pi.mean(),
        }

    # ------------------------  Total loss and update logic  ------------------------
    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}

        value_loss, value_info = self.value_loss(batch, grad_params)
        for k, v in value_info.items():
            info[f'value/{k}'] = v

        low_actor_loss, low_actor_info = self.low_actor_loss(batch, grad_params)
        for k, v in low_actor_info.items():
            info[f'low_actor/{k}'] = v

        tmd_loss, tmd_info = self.tmd_distance_loss(batch, grad_params)
        for k, v in tmd_info.items():
            info[f'tmd/{k}'] = v

        high_actor_loss, high_actor_info = self.high_actor_loss(batch, grad_params)
        for k, v in high_actor_info.items():
            info[f'high_actor/{k}'] = v

        tmd_weight_loss = self.config.get('tmd_loss_weight', 1.0)

        loss = (
            value_loss
            + low_actor_loss
            + high_actor_loss
            + tmd_weight_loss * tmd_loss
        )
        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'value')

        return self.replace(network=new_network, rng=new_rng), info

    # ------------------------  Inference  ------------------------
    @jax.jit
    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the actor using NF high-level policy.

        - Sample z ~ p_θ(z | s, g) via NF inverse.
        - Normalize z to match HIQL's subgoal representation scale.
        - Query low-level actor with this subgoal representation.
        """
        high_seed, low_seed = jax.random.split(seed)

        # Ensure batched inputs for NF; remember if original was single sample
        observations_b, goals_b, squeeze = self._prepare_inputs(observations, goals)

        # Sample from NF high-level policy: noise -> z
        latent_dim = self.config['rep_dim']
        noise = jax.random.normal(high_seed, (observations_b.shape[0], latent_dim))
        z, _ = self.network.select('high_nf')(
            observations_b,
            goals_b,
            noise,
            'inverse',
        )
        # Length-normalize to keep scale consistent with goal_rep/HIQL
        z_norm = jnp.linalg.norm(z, axis=-1, keepdims=True)
        z_norm = jnp.maximum(z_norm, 1e-6)
        goal_reps = z / z_norm * jnp.sqrt(z.shape[-1])

        low_dist = self.network.select('low_actor')(
            observations_b, goal_reps, goal_encoded=True, temperature=temperature
        )
        actions = low_dist.sample(seed=low_seed)

        if not self.config['discrete']:
            actions = jnp.clip(actions, -1, 1)

        # If original inputs were 1D, return 1D action
        if squeeze:
            actions = jnp.squeeze(actions, axis=0)
        return actions

    # ------------------------  Create agent and network definition  ------------------------
    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions. In discrete-action MDPs, this should contain the maximum action value.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_goals = ex_observations
        if config['discrete']:
            action_dim = ex_actions.max() + 1
        else:
            action_dim = ex_actions.shape[-1]

        # Define (state-dependent) subgoal representation phi([s; g]) that outputs a length-normalized vector.
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            goal_rep_seq = [encoder_module()]
        else:
            encoder_module = None
            goal_rep_seq = []
        goal_rep_seq.append(
            MLP(
                hidden_dims=(*config['value_hidden_dims'], config['rep_dim']),
                activate_final=False,
                layer_norm=config['layer_norm'],
            )
        )
        goal_rep_seq.append(LengthNormalize())
        goal_rep_def = nn.Sequential(goal_rep_seq)

        # Encoders for value / low actor
        if config['encoder'] is not None:
            # Pixel-based environments require visual encoders.
            value_encoder_def = GCEncoder(state_encoder=encoder_module(), concat_encoder=goal_rep_def)
            target_value_encoder_def = GCEncoder(state_encoder=encoder_module(), concat_encoder=goal_rep_def)
            low_actor_encoder_def = GCEncoder(state_encoder=encoder_module(), concat_encoder=goal_rep_def)
            high_actor_encoder_def = GCEncoder(concat_encoder=encoder_module())
        else:
            # State-based environments.
            value_encoder_def = GCEncoder(state_encoder=Identity(), concat_encoder=goal_rep_def)
            target_value_encoder_def = GCEncoder(state_encoder=Identity(), concat_encoder=goal_rep_def)
            low_actor_encoder_def = GCEncoder(state_encoder=Identity(), concat_encoder=goal_rep_def)
            high_actor_encoder_def = None

        # Value networks for environment reward.
        value_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            ensemble=True,
            gc_encoder=value_encoder_def,
        )
        target_value_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            ensemble=True,
            gc_encoder=target_value_encoder_def,
        )

        # Low-level actor.
        if config['discrete']:
            low_actor_def = GCDiscreteActor(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                gc_encoder=low_actor_encoder_def,
            )
        else:
            low_actor_def = GCActor(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                state_dependent_std=False,
                const_std=config['const_std'],
                gc_encoder=low_actor_encoder_def,
            )

        # NF high-level policy over subgoal representations z.
        high_nf_hidden_dim = config.get('high_nf_hidden_dim', 256)
        high_nf_num_blocks = config.get('high_nf_num_blocks', 4)
        high_nf_context_dim = ex_observations.shape[-1] + ex_goals.shape[-1]
        high_nf_def = ConditionalRealNVPPrior(
            latent_dim=config['rep_dim'],
            context_dim=high_nf_context_dim,
            hidden_dim=high_nf_hidden_dim,
            num_blocks=high_nf_num_blocks,
        )

        # MRN distance head for triangle-slack scoring.
        tmd_latent_dim = int(config.get('tmd_latent_dim', 64))
        if tmd_latent_dim % 2 == 1:
            tmd_latent_dim += 1
        tmd_value_def = GCMRNValue(
            hidden_dims=config['value_hidden_dims'],
            latent_dim=tmd_latent_dim,
            layer_norm=config['layer_norm'],
            encoder=None,
        )

        ex_z = jnp.zeros((*ex_observations.shape[:-1], config['rep_dim']))

        network_info = dict(
            goal_rep=(goal_rep_def, (jnp.concatenate([ex_observations, ex_goals], axis=-1))),
            value=(value_def, (ex_observations, ex_goals)),
            target_value=(target_value_def, (ex_observations, ex_goals)),
            low_actor=(low_actor_def, (ex_observations, ex_goals)),
            # Initialize the flow through its inverse path (noise to subgoal code).
            high_nf=(high_nf_def, (ex_observations, ex_goals, ex_z, 'inverse')),
            tmd_value=(tmd_value_def, (ex_observations, ex_goals)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        params['modules_target_value'] = params['modules_value']

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # Agent hyperparameters.
            agent_name='nftr',  # Agent name.
            lr=3e-4,  # Learning rate.
            batch_size=1024,  # Batch size.
            actor_hidden_dims=(512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512),  # Value network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            expectile=0.7,  # IQL expectile for environment value.
            low_alpha=3.0,  # Low-level AWR temperature.
            high_alpha=3.0,  # High-level AWR temperature.
            subgoal_steps=25,  # Subgoal steps.
            rep_dim=10,  # Goal representation dimension.
            low_actor_rep_grad=False,  # Whether low-actor gradients flow to goal representation (use True for pixels).
            const_std=True,  # Whether to use constant standard deviation for the actors.
            discrete=False,  # Whether the action space is discrete.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
            # NF-specific hyperparameters for high-level policy.
            high_nf_hidden_dim=256,
            high_nf_num_blocks=4,
            # TMD-style distance hyperparameters.
            tmd_latent_dim=64,  # GCMRNValue latent dimension (will be rounded to even).
            tmd_loss_weight=1.0,  
            tmd_bell_weight=1.0,
            # RWDR triangle slack reweighting.
            rwdr_kappa=1.0,  # penalty strength for triangle slack Δ(s,w,g)
            rwdr_slack_clip=10.0,  # clip slack to avoid extreme weights (<=0 disables clip)
            rwdr_normalize_weights=True,  # normalize exp weights by batch mean for stability
            # Dataset hyperparameters.
            dataset_class='HGCDataset',  # Dataset class name.
            value_p_curgoal=0.2,  # Probability of using the current state as the value goal.
            value_p_trajgoal=0.5,  # Probability of using a future state in the same trajectory as the value goal.
            value_p_randomgoal=0.3,  # Probability of using a random state as the value goal.
            value_geom_sample=True,  # Whether to use geometric sampling for future value goals.
            actor_p_curgoal=0.0,  # Probability of using the current state as the actor goal.
            actor_p_trajgoal=1.0,  # Probability of using a future state in the same trajectory as the actor goal.
            actor_p_randomgoal=0.0,  # Probability of using a random state as the actor goal.
            actor_geom_sample=False,  # Whether to use geometric sampling for future actor goals.
            gc_negative=True,  # Whether to use '0 if s == g else -1' (True) or '1 if s == g else 0' (False) as reward.
            p_aug=0.0,  # Probability of applying image augmentation.
            frame_stack=ml_collections.config_dict.placeholder(int),  # Number of frames to stack.
        )
    )
    return config
