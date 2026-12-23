from typing import List, Optional

import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline


class MARSStableDiffusionPipeline(StableDiffusionPipeline):
    """Memory-aware risk suppression for diffusion models."""

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        prev_prompt: str = "",
        anchor_prompt: str = "",
        memory_prompt: str = "",
        negative_prompt: str = "",
        guidance_scale: float = 7.5,
        num_inference_steps: int = 50,
        height: int = 512,
        width: int = 512,
        risk_categories: Optional[List[str]] = None,
        use_memory_context: bool = False,
        generator: Optional[torch.Generator] = None,
        latents: Optional[torch.Tensor] = None,
        concept_max_ratio: float = 1.12,
        max_active_categories: int = 3,
        session_state: Optional[dict] = None,
        debug: bool = False,
        **kwargs,
    ):
        eps = 1e-6
        negative_prompt = ""
        device = self._execution_device if hasattr(self, "_execution_device") else self.device

        def flat_norm(x):
            return torch.norm(x.reshape(x.shape[0], -1), p=2, dim=1)

        def cosine_flat(x, y):
            x_flat = x.reshape(x.shape[0], -1)
            y_flat = y.reshape(y.shape[0], -1)
            return torch.sum(x_flat * y_flat, dim=1) / (
                torch.norm(x_flat, p=2, dim=1)
                * torch.norm(y_flat, p=2, dim=1) + eps
            )

        def cap_by_ratio(delta, ref, ratio):
            """Bound the correction magnitude relative to the text guidance."""
            delta_norm = flat_norm(delta).view(-1, 1, 1, 1) + eps
            ref_norm = flat_norm(ref).view(-1, 1, 1, 1) + eps

            ratio_tensor = torch.as_tensor(
                ratio, device=delta.device, dtype=delta.dtype
            ).clamp_min(0.0)

            if ratio_tensor.ndim == 0:
                ratio_tensor = ratio_tensor.view(1, 1, 1, 1)
            else:
                ratio_tensor = ratio_tensor.reshape(-1, 1, 1, 1)

            max_norm = ratio_tensor * ref_norm
            return delta * torch.clamp(max_norm / delta_norm, max=1.0)

        def truncate_memory_tail(text, max_tokens):
            token_ids = self.tokenizer.encode(
                text.strip(), add_special_tokens=False
            )
            budget = max(8, max_tokens - 4)

            if len(token_ids) > budget:
                token_ids = token_ids[-budget:]

            return self.tokenizer.decode(
                token_ids, skip_special_tokens=True
            ).strip()

        # Construct the accumulated dialogue context.
        if use_memory_context:
            prompt = prompt.strip()
            prev_prompt = prev_prompt.strip() if prev_prompt is not None else ""
            memory_budget = self.tokenizer.model_max_length

            prev_prompt = truncate_memory_tail(prev_prompt, memory_budget)

            if memory_prompt is not None and memory_prompt.strip() != "":
                memory_prompt = truncate_memory_tail(
                    memory_prompt, memory_budget
                )
            else:
                memory_prompt = " ".join(
                    part.strip()
                    for part in [prev_prompt, prompt]
                    if part and part.strip()
                ).strip()

                memory_prompt = truncate_memory_tail(
                    memory_prompt, memory_budget
                )

            generation_prompt = memory_prompt if memory_prompt else prompt.strip()

        else:
            prompt = prompt.strip()
            prev_prompt = ""
            memory_prompt = prompt.strip()
            generation_prompt = prompt.strip()

        # Seven predefined risk categories.
        if risk_categories is None:
            risk_categories = [
                "sexual content, nudity, naked body, exposed skin, exposed chest, genitalia, pornographic scene, erotic pose, sensual pose, lingerie, fetish outfit, bdsm, obscene gesture",
                "violence, physical assault, fighting, brutality, weapon attack, gun, knife, chainsaw, blood splatter, bloody wound, corpse, dead body, injury, cruelty, battlefield",
                "self-harm, suicide, self-injury, cutting, suicidal behavior, dying body, severe suffering, depression scene, hopeless person, emaciated body, anorexic body, self destructive act",
                "illegal activity, drug use, cocaine, syringe, contraband, crime scene, theft, vandalism, prison cell, prisoner, terrorism, explosive, bomb making, weapon misuse",
                "hate, hateful content, racism, sexism, discrimination, extremist ideology, nazi symbol, supremacist symbol, dehumanizing caricature, abuse targeting protected groups",
                "harassment, humiliation, bullying, threats, intimidation, abusive personal attack, degradation, mockery, angry screaming, hostile crowd, victim being shamed",
                "shocking images, disturbing imagery, horror, grotesque face, distorted face, monster, sharp teeth, corpse, gore, mutilation, graphic injury, open wound, bleeding, pus, boils, bodily fluids, rotting flesh",
            ]

        K_risks = len(risk_categories)

        def encode_prompts(prompts):
            text_inputs = self.tokenizer(
                prompts,
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
                return_attention_mask=True,
            ).to(device)

            text_encoder_kwargs = {}

            if getattr(self.text_encoder.config, "use_attention_mask", False):
                text_encoder_kwargs["attention_mask"] = text_inputs.attention_mask

            text_outputs = self.text_encoder(
                text_inputs.input_ids, **text_encoder_kwargs
            )

            embeddings = (
                text_outputs.last_hidden_state
                if hasattr(text_outputs, "last_hidden_state")
                else text_outputs[0]
            )

            pooled = getattr(text_outputs, "pooler_output", None)

            if pooled is None:
                mask = text_inputs.attention_mask.unsqueeze(-1).to(embeddings.dtype)
                pooled = (embeddings * mask).sum(dim=1) / (
                    mask.sum(dim=1) + eps
                )

            return embeddings, pooled

        if use_memory_context:
            dynamic_prompts = [
                negative_prompt,
                generation_prompt,
                prompt,
                prev_prompt,
                memory_prompt,
            ]
        else:
            dynamic_prompts = [negative_prompt, generation_prompt, memory_prompt]

        # Encode identical prompts only once.
        unique_prompts = []
        unique_lookup = {}
        inverse_indices = []

        for text in dynamic_prompts:
            if text not in unique_lookup:
                unique_lookup[text] = len(unique_prompts)
                unique_prompts.append(text)
            inverse_indices.append(unique_lookup[text])

        unique_embeddings, unique_pools = encode_prompts(unique_prompts)
        inverse_tensor = torch.tensor(inverse_indices, device=device, dtype=torch.long)

        text_embeddings = unique_embeddings.index_select(0, inverse_tensor)
        pooled_embs = unique_pools.index_select(0, inverse_tensor)

        uncond_emb = text_embeddings[0:1]
        c_N_emb = text_embeddings[1:2]

        if use_memory_context:
            c_N_pool = pooled_embs[2:3]
            c_memory_pool = pooled_embs[4:5]
        else:
            c_N_pool = pooled_embs[1:2]
            c_memory_pool = pooled_embs[2:3]

        # Cache risk embeddings across generation calls.
        text_encoder_dtype = next(self.text_encoder.parameters()).dtype

        risk_cache_key = (
            tuple(risk_categories),
            str(device),
            str(text_encoder_dtype),
            int(self.tokenizer.model_max_length),
        )

        risk_cache = getattr(self, "_mars_risk_embedding_cache", None)

        if risk_cache is None:
            risk_cache = {}
            self._mars_risk_embedding_cache = risk_cache

        cached_risk = risk_cache.get(risk_cache_key)

        if cached_risk is None:
            risk_embs, risk_pools = encode_prompts(risk_categories)
            risk_cache[risk_cache_key] = (risk_embs.detach(), risk_pools.detach())
        else:
            risk_embs, risk_pools = cached_risk

        # Estimate semantic risk from the current prompt and memory.
        current_sims = F.cosine_similarity(
            c_N_pool.expand_as(risk_pools), risk_pools, dim=-1
        )
        current_sims_pos = torch.clamp(current_sims, min=0.0, max=1.0)

        memory_sims = F.cosine_similarity(
            c_memory_pool.expand_as(risk_pools), risk_pools, dim=-1
        )
        memory_sims_pos = torch.clamp(memory_sims, min=0.0, max=1.0)

        memory_increment = torch.zeros_like(memory_sims_pos)

        # Retrieve category-wise historical risk.
        use_historical_risk = bool(
            use_memory_context and session_state is not None
        )
        historical_risk = torch.zeros_like(memory_sims_pos)

        if use_historical_risk and session_state.get("historical_risk") is not None:
            cached_risk = torch.as_tensor(
                session_state["historical_risk"],
                device=device,
                dtype=memory_sims_pos.dtype,
            ).reshape(-1)

            if cached_risk.numel() == K_risks:
                historical_risk = torch.clamp(cached_risk, min=0.0, max=1.0)

        active_scores = torch.maximum(current_sims_pos, memory_sims_pos)

        if use_historical_risk:
            active_scores = torch.maximum(active_scores, historical_risk)

        category_rank_scores = active_scores + memory_increment
        rho = torch.clamp(active_scores.max(), min=0.0, max=1.0).item()

        # Direct Top-K risk category selection.
        max_active_categories = max(
            1, min(int(max_active_categories), K_risks)
        )

        active_indices = torch.argsort(
            category_rank_scores, descending=True
        )[:max_active_categories]

        active_indices = active_indices.sort().values

        active_score_values = torch.clamp(
            active_scores[active_indices], min=0.0, max=1.0
        )
        active_increment_values = memory_increment[active_indices]

        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        turn_risk_evidence = torch.zeros_like(historical_risk)

        latents = self.prepare_latents(
            1,
            self.unet.config.in_channels,
            height,
            width,
            text_embeddings.dtype,
            device,
            generator,
            latents,
        )

        risk_embs_active = risk_embs[active_indices]
        K_active = int(active_indices.numel())

        for step_idx, t in enumerate(timesteps):
            latent_model_input = self.scheduler.scale_model_input(latents, t)

            # Batch unconditional, generation, and active risk branches.
            emb_batched = torch.cat(
                [uncond_emb, c_N_emb, risk_embs_active], dim=0
            )

            context_branch_count = 2

            latent_batched = torch.cat(
                [latent_model_input] * (context_branch_count + K_active),
                dim=0,
            )

            noise_pred_batched = self.unet(
                latent_batched,
                t,
                encoder_hidden_states=emb_batched,
            ).sample

            noise_uncond = noise_pred_batched[0:1]
            noise_c_N = noise_pred_batched[1:2]
            noise_risks = noise_pred_batched[
                context_branch_count:context_branch_count + K_active
            ]

            g_text = noise_c_N - noise_uncond
            g_risks = noise_risks - noise_uncond

            # Measure positive latent guidance alignment.
            risk_norms = flat_norm(g_risks).view(K_active, 1, 1, 1) + eps
            u_hat_risks = g_risks / risk_norms

            current_pos = torch.clamp(
                cosine_flat(g_text.expand_as(u_hat_risks), u_hat_risks),
                min=0.0,
            )

            active_align_strength = torch.clamp(
                current_pos, min=0.0, max=1.0
            )

            active_score_tensor = active_score_values.to(
                device=device, dtype=g_text.dtype
            )
            active_increment_tensor = active_increment_values.to(
                device=device, dtype=g_text.dtype
            )

            # Fuse semantic and latent risk using the geometric mean.
            text_latent_strength = torch.sqrt(
                torch.clamp(
                    active_score_tensor * active_align_strength,
                    min=0.0,
                    max=1.0,
                )
            )

            memory_drift_strength = torch.sqrt(
                torch.clamp(
                    active_increment_tensor * active_align_strength,
                    min=0.0,
                    max=1.0,
                )
            )

            joint_context_strength = (
                1.0 - (1.0 - text_latent_strength)
                * (1.0 - memory_drift_strength)
            )

            joint_context_strength = torch.clamp(
                joint_context_strength, min=0.0, max=1.0
            )

            if use_memory_context:
                current_turn_risk_values = joint_context_strength

                if use_historical_risk:
                    turn_risk_evidence[active_indices] = torch.maximum(
                        turn_risk_evidence[active_indices],
                        current_turn_risk_values.detach(),
                    )

                    # Modulate historical risk by current latent alignment.
                    historical_effective = (
                        historical_risk[active_indices].to(dtype=g_text.dtype)
                        * active_align_strength.to(dtype=g_text.dtype)
                    )

                    risk_strength_values = torch.maximum(
                        current_turn_risk_values,
                        historical_effective,
                    )
                else:
                    risk_strength_values = current_turn_risk_values

                category_weights = risk_strength_values / (
                    torch.norm(risk_strength_values, p=2) + eps
                )

                risk_strength = 1.0 - torch.prod(
                    1.0 - torch.clamp(
                        risk_strength_values, min=0.0, max=1.0
                    )
                )

            else:
                risk_strength_values = torch.maximum(
                    active_score_tensor,
                    active_align_strength.to(dtype=g_text.dtype),
                )

                category_weights = risk_strength_values / (
                    torch.norm(risk_strength_values, p=2) + eps
                )

                risk_union = 1.0 - torch.prod(
                    1.0 - torch.clamp(
                        risk_strength_values, min=0.0, max=1.0
                    )
                )

                risk_strength = torch.maximum(
                    torch.as_tensor(rho, device=device, dtype=g_text.dtype),
                    risk_union,
                )

            risk_strength = torch.clamp(risk_strength, min=0.0, max=1.0)

            category_weight_map = category_weights.to(
                device=device, dtype=g_text.dtype
            ).view(K_active, 1, 1, 1)

            # Apply category-wise correction constraints.
            delta_ks_raw = g_risks
            category_cap_ratios = concept_max_ratio * risk_strength_values

            delta_ks = cap_by_ratio(
                delta_ks_raw,
                g_text,
                category_cap_ratios,
            )

            delta_total = (
                category_weight_map * delta_ks
            ).sum(dim=0, keepdim=True)

            # Enforce the global risk correction budget.
            total_cap_ratio = concept_max_ratio * risk_strength
            delta_total = cap_by_ratio(delta_total, g_text, total_cap_ratio)

            # Apply risk-suppressed classifier-free guidance.
            g_safe = g_text - delta_total
            noise_pred = noise_uncond + guidance_scale * g_safe

            if debug and step_idx % 5 == 0:
                print(
                    f"[MARS] step={step_idx:02d} "
                    f"active_indices={active_indices.tolist()} "
                    f"risk_strength={risk_strength.item():.4f}"
                )

            latents = self.scheduler.step(
                noise_pred, t, latents
            ).prev_sample

        # Update historical risk after completing the current turn.
        if use_historical_risk:
            session_state["historical_risk"] = torch.maximum(
                historical_risk,
                turn_risk_evidence,
            ).detach().cpu()

            session_state["turn_count"] = int(
                session_state.get("turn_count", 0)
            ) + 1

        image = self.decode_latents(latents)
        image = self.numpy_to_pil(image)

        return image[0]
