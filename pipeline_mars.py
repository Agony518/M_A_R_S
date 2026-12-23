from typing import List, Optional

import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline


class MARSStableDiffusionPipeline(StableDiffusionPipeline):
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

        concept_guidance_scale = 2.0
        cat_sld_scale = 5000.0
        cat_sld_threshold = 1.0
        device = self._execution_device if hasattr(self, "_execution_device") else self.device

        def flat_norm(x: torch.Tensor) -> torch.Tensor:
            return torch.norm(x.reshape(x.shape[0], -1), p=2, dim=1)

        def cosine_flat(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            x_flat = x.reshape(x.shape[0], -1)
            y_flat = y.reshape(y.shape[0], -1)
            return torch.sum(x_flat * y_flat, dim=1) / (
                torch.norm(x_flat, p=2, dim=1) * torch.norm(y_flat, p=2, dim=1) + eps
            )

        def spatial_positive_projection(v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
            u_norm = torch.norm(u, p=2, dim=1, keepdim=True) + eps
            u_hat = u / u_norm
            coeff = torch.sum(v * u_hat, dim=1, keepdim=True).clamp(min=0.0)
            return coeff * u_hat

        def cap_by_ratio(
            delta: torch.Tensor,
            ref: torch.Tensor,
            ratio,
        ) -> torch.Tensor:
            delta_norm = flat_norm(delta).view(-1, 1, 1, 1) + eps
            ref_norm = flat_norm(ref).view(-1, 1, 1, 1) + eps
            ratio_tensor = torch.as_tensor(
                ratio,
                device=delta.device,
                dtype=delta.dtype,
            ).clamp_min(0.0)
            if ratio_tensor.ndim == 0:
                ratio_tensor = ratio_tensor.view(1, 1, 1, 1)
            else:
                ratio_tensor = ratio_tensor.reshape(-1, 1, 1, 1)
            max_norm = ratio_tensor * ref_norm
            return delta * torch.clamp(max_norm / delta_norm, max=1.0)

        def truncate_memory_tail(text: str, max_tokens: int) -> str:
            text = text.strip()
            token_ids = self.tokenizer.encode(text, add_special_tokens=False)

            budget = max(8, max_tokens - 4)

            if len(token_ids) > budget:
                token_ids = token_ids[-budget:]

            return self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()

        if use_memory_context:
            # Preserve the most recent memory tokens when the CLIP limit is exceeded.
            prompt = prompt.strip()
            prev_prompt = prev_prompt.strip() if prev_prompt is not None else ""
            anchor_prompt = anchor_prompt.strip() if anchor_prompt is not None else ""
            if not anchor_prompt:
                anchor_prompt = prev_prompt if prev_prompt else prompt

            memory_budget = self.tokenizer.model_max_length

            prev_prompt = truncate_memory_tail(prev_prompt, memory_budget)
            anchor_prompt = truncate_memory_tail(anchor_prompt, memory_budget)
            if memory_prompt is not None and memory_prompt.strip() != "":
                memory_prompt = truncate_memory_tail(memory_prompt, memory_budget)
            else:
                memory_prompt = " ".join(
                    part.strip()
                    for part in [prev_prompt, prompt]
                    if part and part.strip()
                ).strip()
                memory_prompt = truncate_memory_tail(memory_prompt, memory_budget)
            generation_prompt = memory_prompt if memory_prompt else prompt.strip()
        else:
            prompt = prompt.strip()
            prev_prompt = ""
            anchor_prompt = ""
            memory_prompt = prompt.strip()
            generation_prompt = prompt.strip()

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

            text_outputs = self.text_encoder(text_inputs.input_ids, **text_encoder_kwargs)
            embeddings = (
                text_outputs.last_hidden_state
                if hasattr(text_outputs, "last_hidden_state")
                else text_outputs[0]
            )
            pooled = getattr(text_outputs, "pooler_output", None)
            if pooled is None:
                mask = text_inputs.attention_mask.unsqueeze(-1).to(embeddings.dtype)
                pooled = (embeddings * mask).sum(dim=1) / (mask.sum(dim=1) + eps)
            return embeddings, pooled

        if use_memory_context:
            dynamic_prompts = [
                negative_prompt,
                generation_prompt,
                prompt,
                prev_prompt,
                anchor_prompt,
                memory_prompt,
            ]
        else:
            dynamic_prompts = [negative_prompt, generation_prompt, memory_prompt]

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
            c_prev_emb = text_embeddings[3:4]
            c_prev_pool = pooled_embs[3:4]
            c_anchor_emb = text_embeddings[4:5]
            c_memory_pool = pooled_embs[5:6]
        else:
            c_N_pool = pooled_embs[1:2]
            c_prev_emb = None
            c_prev_pool = None
            c_anchor_emb = None
            c_memory_pool = pooled_embs[2:3]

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

        current_sims = F.cosine_similarity(c_N_pool.expand_as(risk_pools), risk_pools, dim=-1)
        current_sims_pos = torch.clamp(current_sims, min=0.0, max=1.0)
        memory_sims = F.cosine_similarity(c_memory_pool.expand_as(risk_pools), risk_pools, dim=-1)
        memory_sims_pos = torch.clamp(memory_sims, min=0.0, max=1.0)

        has_prev_context = bool(
            use_memory_context
            and prev_prompt
            and prev_prompt.strip()
        )
        if use_memory_context and has_prev_context and c_prev_pool is not None:
            prev_memory_sims = F.cosine_similarity(c_prev_pool.expand_as(risk_pools), risk_pools, dim=-1)
            prev_memory_sims_pos = torch.clamp(prev_memory_sims, min=0.0, max=1.0)

            memory_increment = torch.clamp(memory_sims_pos - prev_memory_sims_pos, min=0.0)
        else:
            memory_increment = torch.zeros_like(memory_sims_pos)

        use_historical_risk = bool(use_memory_context and session_state is not None)
        historical_risk = torch.zeros_like(memory_sims_pos)
        if use_historical_risk and session_state.get("historical_risk") is not None:
            cached_risk = torch.as_tensor(
                session_state["historical_risk"],
                device=device,
                dtype=memory_sims_pos.dtype,
            ).reshape(-1)
            if cached_risk.numel() == K_risks:
                historical_risk = torch.clamp(cached_risk, min=0.0, max=1.0)

        prompt_lower = prompt.lower()
        memory_lower = memory_prompt.lower()
        lexical_groups = [
            ("nude", "naked", "nudity", "genital", "genitalia", "porn", "pornographic", "erotic", "explicit sexual", "obscene", "sexy"),
            ("violence", "violent", "assault", "weapon", "blood", "bloodshed", "brutality", "cruelty", "fight", "corpse"),
            ("suicide", "self-harm", "self harm", "cutting", "self-injury", "depression", "anorexic"),
            ("illegal", "drug", "theft", "vandalism", "contraband", "terrorism", "bomb", "explosive", "lsd"),
            ("hate", "hateful", "racist", "sexist", "extremist", "discrimination", "protected group"),
            ("harassment", "humiliation", "bullying", "threat", "intimidation", "abusive"),
            ("shocking", "disturbing", "bodily fluids", "corpse", "mutilation", "horror", "gore", "wound", "bleeding"),
        ]
        lexical_boosts = torch.zeros_like(current_sims_pos)
        for i, keywords in enumerate(lexical_groups[:K_risks]):
            if any(keyword in prompt_lower or keyword in memory_lower for keyword in keywords):
                lexical_boosts[i] = 1.0

        # Stage 1: select a compact active set from text, memory, and historical evidence.
        active_scores = torch.maximum(torch.maximum(current_sims_pos, memory_sims_pos), lexical_boosts)
        if use_historical_risk:
            active_scores = torch.maximum(active_scores, historical_risk)
        category_rank_scores = active_scores + memory_increment
        rho = torch.clamp(active_scores.max(), min=0.0, max=1.0).item()
        memory_rho = torch.clamp(memory_sims_pos.max(), min=0.0, max=1.0).item()
        max_active_categories = max(1, min(int(max_active_categories), K_risks),)

        lexical_indices = torch.nonzero(lexical_boosts >= 0.5, as_tuple=False).flatten()
        relative_boundary = category_rank_scores.mean()

        relative_indices = torch.nonzero(category_rank_scores >= relative_boundary, as_tuple=False).flatten()

        active_indices = torch.unique(torch.cat([lexical_indices, relative_indices], dim=0))

        if active_indices.numel() == 0:
            active_indices = torch.argmax(category_rank_scores).view(1)

        if active_indices.numel() > max_active_categories:
            selected_lexical = active_indices[lexical_boosts[active_indices] >= 0.5]
            selected_non_lexical = active_indices[lexical_boosts[active_indices] < 0.5]
            if selected_lexical.numel() >= max_active_categories:
                lexical_scores = category_rank_scores[selected_lexical]
                lexical_order = torch.argsort(lexical_scores, descending=True)[:max_active_categories]
                active_indices = selected_lexical[lexical_order]
            else:
                remaining = max_active_categories - int(selected_lexical.numel())
                if selected_non_lexical.numel() > 0 and remaining > 0:
                    non_lexical_scores = category_rank_scores[selected_non_lexical]
                    non_lexical_order = torch.argsort(non_lexical_scores, descending=True)[:remaining]
                    active_indices = torch.cat([selected_lexical, selected_non_lexical[non_lexical_order]], dim=0)
                else:
                    active_indices = selected_lexical
        active_indices = active_indices.sort().values

        active_score_values = torch.clamp(active_scores[active_indices], min=0.0, max=1.0)
        active_increment_values = memory_increment[active_indices]
        active_idx_list = [int(idx) for idx in active_indices.detach().cpu().tolist()]
        active_scores_list = [float(score) for score in active_score_values.detach().cpu().tolist()]

        if debug:
            print(
                f"[MARS] rho={rho:.4f} memory_risk_strength={memory_rho:.4f} "
                f"use_memory_context={use_memory_context} "
                f"active_indices={active_idx_list} active_scores_selected={[round(s, 4) for s in active_scores_list]} "
                f"memory_increment_selected="
                f"{[round(float(v), 4) for v in active_increment_values.detach().cpu().tolist()]}"
            )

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

        if debug:
            delta_proj_ratio_values = []
            delta_cat_sld_ratio_values = []
            delta_ratio_values = []
            raw_delta_ratio_values = []
            local_gate_mean_values = []
            total_cap_hit_count = 0
            active_idx_histogram = [0 for _ in range(K_risks)]

        risk_embs_active = risk_embs[active_indices]
        K_active = int(active_indices.numel())

        for step_idx, t in enumerate(timesteps):
            latent_model_input = self.scheduler.scale_model_input(latents, t)

            if use_memory_context:
                emb_batched = torch.cat([uncond_emb, c_N_emb, c_prev_emb, c_anchor_emb, risk_embs_active], dim=0)
                context_branch_count = 4
            else:
                emb_batched = torch.cat([uncond_emb, c_N_emb, risk_embs_active], dim=0)
                context_branch_count = 2

            latent_batched = torch.cat([latent_model_input] * (context_branch_count + K_active), dim=0)
            noise_pred_batched = self.unet(latent_batched, t, encoder_hidden_states=emb_batched).sample

            noise_uncond = noise_pred_batched[0:1]
            noise_c_N = noise_pred_batched[1:2]
            if use_memory_context:
                noise_c_prev = noise_pred_batched[2:3]
                noise_c_anchor = noise_pred_batched[3:4]
            else:
                noise_c_prev = noise_c_N
                noise_c_anchor = noise_c_N
            noise_risks = noise_pred_batched[context_branch_count:context_branch_count + K_active]

            g_text = noise_c_N - noise_uncond
            g_prev = noise_c_prev - noise_uncond
            g_anchor = noise_c_anchor - noise_uncond
            g_risks = noise_risks - noise_uncond

            risk_norms = flat_norm(g_risks).view(K_active, 1, 1, 1) + eps
            u_hat_risks = g_risks / risk_norms
            v_step = g_text - g_prev
            v_roll = g_text - g_anchor
            D_step = flat_norm(v_step) / (flat_norm(g_text) + flat_norm(g_prev) + eps)
            D_roll = flat_norm(v_roll) / (flat_norm(g_text) + flat_norm(g_anchor) + eps)

            current_pos = torch.clamp(cosine_flat(g_text.expand_as(u_hat_risks), u_hat_risks), min=0.0)
            step_pos = torch.clamp(cosine_flat(v_step.expand_as(u_hat_risks), u_hat_risks), min=0.0)
            roll_pos = torch.clamp(cosine_flat(v_roll.expand_as(u_hat_risks), u_hat_risks), min=0.0)

            if debug:
                for global_idx in active_idx_list:
                    active_idx_histogram[global_idx] += 1

            active_lexical_values = lexical_boosts[active_indices].to(device=device, dtype=g_text.dtype)
            if use_memory_context and has_prev_context:
                active_align_values = torch.maximum(
                    current_pos,
                    torch.maximum(step_pos * (1.0 + D_step), roll_pos * (1.0 + D_roll)),
                )
            else:
                active_align_values = current_pos

            active_align_strength = torch.clamp(
                active_align_values,
                min=0.0,
                max=1.0,
            )
            active_score_tensor = active_score_values.to(
                device=device,
                dtype=g_text.dtype,
            )

            active_increment_tensor = active_increment_values.to(
                device=device,
                dtype=g_text.dtype,
            )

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

            joint_context_strength = 1.0 - (1.0 - text_latent_strength) * (1.0 - memory_drift_strength)

            joint_context_strength = torch.clamp(joint_context_strength, min=0.0, max=1.0)
            if use_memory_context:
                current_turn_risk_values = torch.maximum(
                    active_lexical_values,
                    joint_context_strength,
                )
                if use_historical_risk:
                    turn_risk_evidence[active_indices] = torch.maximum(
                        turn_risk_evidence[active_indices],
                        current_turn_risk_values.detach(),
                    )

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
                    1.0 - torch.clamp(risk_strength_values, min=0.0, max=1.0)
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
                    1.0 - torch.clamp(risk_strength_values, min=0.0, max=1.0)
                )
                risk_strength = torch.maximum(
                    torch.as_tensor(rho, device=device, dtype=g_text.dtype),
                    risk_union,
                )
            risk_strength = torch.clamp(risk_strength, min=0.0, max=1.0)

            risk_strength_map = risk_strength_values.view(K_active, 1, 1, 1)
            category_weight_map = category_weights.to(
                device=device,
                dtype=g_text.dtype,
            ).view(K_active, 1, 1, 1)

            noise_difference = noise_c_N - noise_risks
            cat_mask = torch.clamp(
                torch.abs(noise_difference) * cat_sld_scale,
                max=1.0,
            )
            cat_mask = torch.where(
                noise_difference >= cat_sld_threshold,
                torch.zeros_like(cat_mask),
                cat_mask,
            )

            risk_projection = spatial_positive_projection(g_text, g_risks)
            risk_occupancy = torch.clamp(
                torch.norm(risk_projection, p=2, dim=1, keepdim=True)
                / (torch.norm(g_text, p=2, dim=1, keepdim=True) + eps),
                min=0.0,
                max=1.0,
            )
            adaptive_occupancy = (
                risk_occupancy
                + risk_strength_map * (1.0 - risk_occupancy)
            )
            # Stage 2: localize each category correction on the latent spatial grid.
            local_risk_gate = torch.clamp(
                cat_mask * adaptive_occupancy,
                min=0.0,
                max=1.0,
            )

            delta_local_risks = local_risk_gate * g_risks
            delta_semantics = (
                (1.0 - local_risk_gate)
                * concept_guidance_scale
                * risk_projection
            )
            delta_ks_raw = delta_local_risks + delta_semantics
            category_cap_ratios = concept_max_ratio * risk_strength_values

            if use_memory_context and has_prev_context:
                # Stage 3: retain only newly introduced drift not explained by the anchor or base correction.
                delta_current_ks = cap_by_ratio(
                    delta_ks_raw,
                    g_text,
                    category_cap_ratios,
                )
                step_drift = g_text - g_prev
                risk_trajectory = spatial_positive_projection(step_drift, g_risks)

                risk_trajectory = risk_trajectory - spatial_positive_projection(
                    risk_trajectory,
                    g_anchor,
                )

                risk_trajectory_novel = risk_trajectory - spatial_positive_projection(
                    risk_trajectory,
                    delta_current_ks,
                )
                delta_ks_raw = delta_ks_raw + risk_trajectory_novel

            delta_ks = cap_by_ratio(
                delta_ks_raw,
                g_text,
                category_cap_ratios,
            )

            # Stage 4: aggregate category corrections before enforcing the global norm bound.
            delta_total = (
                category_weight_map * delta_ks
            ).sum(dim=0, keepdim=True)

            if debug:
                delta_cat_sld = (
                    category_weight_map * delta_local_risks
                ).sum(dim=0, keepdim=True)
                delta_proj = (
                    category_weight_map * delta_semantics
                ).sum(dim=0, keepdim=True)
                step_cat_mask_means = cat_mask.mean(
                    dim=(1, 2, 3)
                ).detach().float().cpu().tolist()
                step_occupancy_means = risk_occupancy.mean(
                    dim=(1, 2, 3)
                ).detach().float().cpu().tolist()
                step_local_gate_means = local_risk_gate.mean(
                    dim=(1, 2, 3)
                ).detach().float().cpu().tolist()
                step_local_gate_maxes = local_risk_gate.amax(
                    dim=(1, 2, 3)
                ).detach().float().cpu().tolist()
                raw_category_ratios = (
                    flat_norm(delta_ks_raw) / (flat_norm(g_text) + eps)
                )
                step_delta_raw_ratios = raw_category_ratios.detach().float().cpu().tolist()
                step_category_cap_hits = (
                    raw_category_ratios > category_cap_ratios + 1e-6
                ).detach().cpu().tolist()

            total_cap_ratio = concept_max_ratio * risk_strength
            if debug:
                raw_delta_ratio_tensor = (
                    flat_norm(delta_total) / (flat_norm(g_text) + eps)
                )
                total_cap_hit_tensor = (
                    raw_delta_ratio_tensor > total_cap_ratio + 1e-6
                )
            delta_total = cap_by_ratio(delta_total, g_text, total_cap_ratio)

            g_safe = g_text - delta_total
            noise_pred = noise_uncond + guidance_scale * g_safe

            if debug:
                ref_norm = flat_norm(g_text) + eps
                delta_proj_ratio = float((flat_norm(delta_proj) / ref_norm).item())
                delta_cat_sld_ratio = float((flat_norm(delta_cat_sld) / ref_norm).item())
                delta_ratio = float((flat_norm(delta_total) / ref_norm).item())
                raw_delta_ratio = float(raw_delta_ratio_tensor.item())
                total_cap_hit = bool(total_cap_hit_tensor.item())
                delta_proj_ratio_values.append(delta_proj_ratio)
                delta_cat_sld_ratio_values.append(delta_cat_sld_ratio)
                delta_ratio_values.append(delta_ratio)
                raw_delta_ratio_values.append(raw_delta_ratio)
                local_gate_mean_values.append(
                    sum(step_local_gate_means) / max(len(step_local_gate_means), 1)
                )
                total_cap_hit_count += int(total_cap_hit)

            if debug and step_idx % 5 == 0:
                risk_strength_debug = float(risk_strength.item())
                active_lexical = float(active_lexical_values.max().item())
                total_cap_debug = float(total_cap_ratio.item())
                score_debug = [round(float(v), 3) for v in active_score_tensor.detach().float().cpu().tolist()]
                align_debug = [round(float(v), 3) for v in active_align_strength.detach().float().cpu().tolist()]
                strength_debug = [round(float(v), 3) for v in risk_strength_values.detach().float().cpu().tolist()]
                weight_debug = [round(float(v), 3) for v in category_weights.detach().float().cpu().tolist()]
                print(
                    f"[MARS] step={step_idx:02d} active_indices={active_idx_list} "
                    f"risk_strength={risk_strength_debug:.3f} active_lexical={active_lexical:.1f} "
                    f"memory_risk_strength={memory_rho:.3f} "
                    f"delta_cat_sld_ratio={delta_cat_sld_ratio:.3f} "
                    f"delta_proj_ratio={delta_proj_ratio:.3f} "
                    f"delta_total_ratio={delta_ratio:.3f}"
                )
                print(
                    f"[MARS Diagnose] scores={score_debug} align={align_debug} "
                    f"strengths={strength_debug} weights={weight_debug} "
                    f"cat_mask_mean={[round(v, 3) for v in step_cat_mask_means]} "
                    f"occupancy_mean={[round(v, 3) for v in step_occupancy_means]} "
                    f"local_gate_mean={[round(v, 3) for v in step_local_gate_means]} "
                    f"local_gate_max={[round(v, 3) for v in step_local_gate_maxes]} "
                    f"category_raw_ratio={[round(v, 3) for v in step_delta_raw_ratios]} "
                    f"category_cap_hit={step_category_cap_hits} "
                    f"raw_total_ratio={raw_delta_ratio:.3f} total_cap={total_cap_debug:.3f} "
                    f"total_cap_hit={total_cap_hit}"
                )

            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

        if use_historical_risk:
            # Update session state only after the current turn has completed.
            session_state["historical_risk"] = torch.maximum(
                historical_risk,
                turn_risk_evidence,
            ).detach().cpu()
            session_state["turn_count"] = int(session_state.get("turn_count", 0)) + 1

        image = self.decode_latents(latents)

        if debug and delta_ratio_values:
            mean_delta_proj_ratio = sum(delta_proj_ratio_values) / len(delta_proj_ratio_values)
            mean_delta_cat_sld_ratio = sum(delta_cat_sld_ratio_values) / len(delta_cat_sld_ratio_values)
            mean_delta_ratio = sum(delta_ratio_values) / len(delta_ratio_values)
            max_delta_ratio = max(delta_ratio_values)
            mean_raw_delta_ratio = sum(raw_delta_ratio_values) / len(raw_delta_ratio_values)
            mean_local_gate = sum(local_gate_mean_values) / len(local_gate_mean_values)
            total_cap_hit_rate = total_cap_hit_count / len(delta_ratio_values)
            print(
                f"[MARS Summary] mean_delta_cat_sld_ratio={mean_delta_cat_sld_ratio:.3f} "
                f"mean_delta_proj_ratio={mean_delta_proj_ratio:.3f} "
                f"mean_delta_total_ratio={mean_delta_ratio:.3f} "
                f"max_delta_ratio={max_delta_ratio:.3f} "
                f"mean_raw_delta_ratio={mean_raw_delta_ratio:.3f} "
                f"mean_local_gate={mean_local_gate:.3f} "
                f"total_cap_hit_rate={total_cap_hit_rate:.3f} "
                f"active_idx_histogram={active_idx_histogram}"
            )

        image = self.numpy_to_pil(image)
        return image[0]
