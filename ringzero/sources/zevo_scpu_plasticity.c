/* ========================================================================= */
/* @file zevo_scpu_plasticity.c                                              */
/* @brief SNN Spiking, Pair-Based STDP & Bounded Hebbian Learning Core     */
/* @standard ANSI C89/90                                                     */
/* ========================================================================= */

#include "zevo_scpu_model.h"

#define SCPU_LEAK_DECAY        0.92f
#define SCPU_REFRACTORY_WINDOW 2.0f
#define SCPU_STDP_TAU_POS      20.0f
#define SCPU_STDP_TAU_NEG      20.0f
#define SCPU_WEIGHT_MIN       (-1.0f)
#define SCPU_WEIGHT_MAX         1.0f

static float scpu_clamp_weight(float w) {
	if (w > SCPU_WEIGHT_MAX) {
		return SCPU_WEIGHT_MAX;
	}
	if (w < SCPU_WEIGHT_MIN) {
		return SCPU_WEIGHT_MIN;
	}
	return w;
}

static float scpu_exp_neg_abs_dt(float abs_dt, float tau) {
	float x;
	if (abs_dt <= 0.0f) {
		return 1.0f;
	}
	if (tau <= 0.0f) {
		return 0.0f;
	}
	x = abs_dt / tau;
	/* Rational Pade approximation for exp(-x) in C90 without libm dependency */
	return 1.0f / (1.0f + x + 0.5f * x * x);
}

static void scpu_apply_stdp_pair(SCPUModelDynamic *model, int pre_idx,
		int post_idx) {
	const SCPUDynamicNode *pre = &model->nodes[pre_idx];
	const SCPUDynamicNode *post = &model->nodes[post_idx];
	int edge_idx = (pre_idx * model->total_nodes) + post_idx;
	float dt;
	float dw = 0.0f;

	if (pre->last_spike_time < 0.0f || post->last_spike_time < 0.0f) {
		return;
	}

	dt = post->last_spike_time - pre->last_spike_time;
	if (dt > 0.0f) {
		/* Causal pre -> post: Long-Term Potentiation (LTP) */
		dw = model->stdp_learning_rate
				* scpu_exp_neg_abs_dt(dt, SCPU_STDP_TAU_POS);
	} else if (dt < 0.0f) {
		/* Anti-causal post -> pre: Long-Term Depression (LTD) */
		dw = -model->stdp_learning_rate
				* scpu_exp_neg_abs_dt(-dt, SCPU_STDP_TAU_NEG);
	}

	model->edge_weights[edge_idx] = scpu_clamp_weight(
			model->edge_weights[edge_idx] + dw);
}

static void scpu_apply_hebbian_step(SCPUModelDynamic *model, float reward_scale) {
	int i;
	int j;
	float lr = model->stdp_learning_rate * reward_scale;

	for (i = 0; i < model->total_nodes; i += 1) {
		for (j = 0; j < model->total_nodes; j += 1) {
			int idx = (i * model->total_nodes) + j;
			float co_fire =
					(model->nodes[i].fired_flag != 0
							&& model->nodes[j].fired_flag != 0) ? 1.0f : 0.0f;
			float inhibition =
					(i != j && model->nodes[j].fired_flag != 0) ?
							model->lateral_inhibition_weight : 0.0f;
			float w = model->edge_weights[idx];

			/* Hebbian LTP on co-firing minus lateral inhibition penalty */
			w = w + (lr * co_fire) - (lr * 0.25f * inhibition);
			model->edge_weights[idx] = scpu_clamp_weight(w);
		}
	}
}

void scpu_snn_stdp_hebbian_tick(SCPUModelDynamic *model,
		const SPUVector8 *input, float dt_step, float modulator_pm) {
	int i;
	int j;
	float reward_scale;

	if (model == NULL || model->nodes == NULL || model->edge_weights == NULL
			|| model->total_nodes <= 0) {
		return;
	}

	model->global_time += dt_step;
	/* Map [0..1000] permille governor score (e.g. Mamdani/entropy) to [0.25..1.50] */
	reward_scale = 0.25f + ((modulator_pm / 1000.0f) * 1.25f);

	/* 1. Integrate synaptic + external drive and evaluate SNN spikes */
	for (i = 0; i < model->total_nodes; i += 1) {
		float syn_drive = 0.0f;
		float ext_drive =
				(input != NULL) ? input->elements[i % SCPU_LATENT_DIM] : 0.0f;

		for (j = 0; j < model->total_nodes; j += 1) {
			if (model->nodes[j].fired_flag != 0) {
				syn_drive += model->edge_weights[(j * model->total_nodes) + i];
			}
		}

		model->nodes[i].fired_flag = 0;
		model->nodes[i].membrane_potential = (model->nodes[i].membrane_potential
				* SCPU_LEAK_DECAY) + syn_drive + ext_drive;

		if (model->nodes[i].membrane_potential >= model->nodes[i].threshold) {
			model->nodes[i].fired_flag = 1;
			model->nodes[i].last_spike_time = model->global_time;
			model->nodes[i].membrane_potential = 0.0f;
		}
	}

	/* 2. Pair-based STDP on spiked pairs */
	for (i = 0; i < model->total_nodes; i += 1) {
		if (model->nodes[i].fired_flag != 0) {
			for (j = 0; j < model->total_nodes; j += 1) {
				if (i != j) {
					scpu_apply_stdp_pair(model, i, j);
					scpu_apply_stdp_pair(model, j, i);
				}
			}
		}
	}

	/* 3. Hebbian + lateral inhibition weight update */
	scpu_apply_hebbian_step(model, reward_scale);
}
