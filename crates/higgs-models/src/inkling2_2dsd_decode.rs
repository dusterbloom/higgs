//! Greedy final-depth decoding with the VarLoop 2DSD drafter.

use mlx_rs::{Array, error::Exception, ops, ops::indexing::IndexOp};

use crate::inkling2::{Inkling2CausalLM, InklingLayerCache};
use crate::inkling2_2dsd::{Inkling2DsdCache, Inkling2DsdContext, Inkling2DsdDrafter};
use crate::inkling2_dspark::InklingSpecRound;

pub struct Inkling2DsdDecode {
    target: Vec<Option<InklingLayerCache>>,
    context: Inkling2DsdCache,
    pending_taps: Vec<Array>,
}

impl Inkling2DsdDecode {
    pub fn validate_target(
        model: &Inkling2CausalLM,
        draft: &Inkling2DsdDrafter,
    ) -> Result<(), Exception> {
        let text = &model.args.text_config;
        let matching_loops = text.loop_config.as_ref().is_some_and(|cfg| {
            cfg.is_varloop && usize::try_from(cfg.num_passes) == Ok(draft.config.target_loops)
        });
        if !matching_loops
            || text.hidden_size != draft.config.hidden_size
            || text.unpadded_vocab_size != draft.config.vocab_size
            || draft
                .config
                .target_layer_ids
                .iter()
                .any(|&layer| layer >= model.num_layers())
        {
            return Err(Exception::custom(
                "Inkling 2DSD requires the matched VarLoop target and trained loop depth",
            ));
        }
        Ok(())
    }

    pub fn prefill(
        model: &mut Inkling2CausalLM,
        draft: &mut Inkling2DsdDrafter,
        prompt: &[u32],
        chunk_size: usize,
    ) -> Result<(Self, u32), Exception> {
        Self::validate_target(model, draft)?;
        if chunk_size == 0 || prompt.is_empty() {
            return Err(Exception::custom(
                "Inkling 2DSD requires a nonempty prompt and chunk size",
            ));
        }
        let mut state = Self {
            target: model.make_cache(),
            context: draft.make_cache(),
            pending_taps: Vec::new(),
        };
        let mut chunks = prompt.chunks(chunk_size).peekable();
        while let Some(chunk) = chunks.next() {
            let (logits, taps) = model.forward_draft_taps(
                &token_array(chunk),
                &mut state.target,
                &draft.config.target_layer_ids,
                false,
            )?;
            if chunks.peek().is_none() {
                let first = greedy_rows(&logits)?
                    .first()
                    .copied()
                    .ok_or_else(|| Exception::custom("Inkling 2DSD prefill returned no token"))?;
                state.pending_taps = taps;
                state.eval_target()?;
                return Ok((state, first));
            }
            draft.prime_final_context(&taps, &mut state.context)?;
            state.eval_target()?;
        }
        Err(Exception::custom("Inkling 2DSD prefill returned no chunks"))
    }

    /// Verify with the target's normal one-row kernel to preserve greedy output.
    pub fn step(
        &mut self,
        model: &mut Inkling2CausalLM,
        draft: &mut Inkling2DsdDrafter,
        pending: u32,
        cap: usize,
    ) -> Result<InklingSpecRound, Exception> {
        let proposals = self.propose(model, draft, pending, cap)?;
        let mut emitted = Vec::with_capacity(proposals.len() + 1);
        let mut committed_taps = Vec::with_capacity(proposals.len() + 1);
        let mut input = pending;
        for expected in proposals.iter().copied().map(Some).chain([None]) {
            let (logits, taps) = model.forward_draft_taps(
                &token_array(&[input]),
                &mut self.target,
                &draft.config.target_layer_ids,
                false,
            )?;
            let next = greedy_rows(&logits)?
                .first()
                .copied()
                .ok_or_else(|| Exception::custom("Inkling 2DSD verifier returned no token"))?;
            emitted.push(next);
            committed_taps.push(taps);
            if expected != Some(next) {
                break;
            }
            input = next;
        }
        self.pending_taps = (0..draft.config.target_layer_ids.len())
            .map(|i| {
                let rows: Vec<_> = committed_taps.iter().map(|taps| &taps[i]).collect();
                ops::concatenate_axis(&rows, 1)
            })
            .collect::<Result<_, _>>()?;
        self.eval_target()?;
        Ok(InklingSpecRound {
            accepted: emitted.len() - 1,
            proposed: proposals.len(),
            tokens: emitted,
        })
    }

    /// Experimental batched verifier for measuring parity and throughput.
    pub fn step_grouped(
        &mut self,
        model: &mut Inkling2CausalLM,
        draft: &mut Inkling2DsdDrafter,
        pending: u32,
        cap: usize,
    ) -> Result<InklingSpecRound, Exception> {
        if cap == 0 {
            return self.step(model, draft, pending, cap);
        }
        let proposals = self.propose(model, draft, pending, cap)?;
        let rows: Vec<_> = std::iter::once(pending)
            .chain(proposals.iter().copied())
            .collect();
        for slot in self.target.iter_mut().flatten() {
            slot.begin_verify();
        }
        let (logits, taps) = model.forward_draft_taps(
            &token_array(&rows),
            &mut self.target,
            &draft.config.target_layer_ids,
            true,
        )?;
        let tokens = greedy_rows(&logits)?;
        if tokens.len() != rows.len() {
            return Err(Exception::custom(
                "Inkling 2DSD verifier returned an invalid row count",
            ));
        }
        let accepted = proposals
            .iter()
            .zip(&tokens)
            .take_while(|(a, b)| a == b)
            .count();
        for slot in self.target.iter_mut().flatten() {
            slot.commit_verified(proposals.len() - accepted);
        }
        let committed = (accepted + 1) as i32;
        self.pending_taps = taps
            .iter()
            .map(|tap| tap.index((.., ..committed, ..)))
            .collect();
        self.eval_target()?;
        Ok(InklingSpecRound {
            accepted,
            proposed: proposals.len(),
            tokens: tokens.into_iter().take(accepted + 1).collect(),
        })
    }

    fn propose(
        &mut self,
        model: &mut Inkling2CausalLM,
        draft: &mut Inkling2DsdDrafter,
        pending: u32,
        cap: usize,
    ) -> Result<Vec<u32>, Exception> {
        let cap = cap.min(draft.config.block_size as usize - 1);
        if cap == 0 {
            draft.prime_final_context(&self.pending_taps, &mut self.context)?;
            return Ok(Vec::new());
        }
        let anchor = model.embed_anchor(pending)?;
        let context = Inkling2DsdContext {
            depth: draft.config.target_loops,
            taps: &self.pending_taps,
        };
        let proposal = draft.propose(
            pending,
            &anchor,
            cap,
            context,
            &mut self.context,
            |hidden| model.lm_head_raw(hidden),
        )?;
        token_vec(&proposal.tokens)
    }

    fn eval_target(&self) -> Result<(), Exception> {
        let mut arrays: Vec<_> = self
            .target
            .iter()
            .flatten()
            .flat_map(|slot| slot.eval_targets())
            .collect();
        arrays.extend(&self.pending_taps);
        crate::mlx_exec::eval(arrays)
    }
}

fn token_array(ids: &[u32]) -> Array {
    Array::from_slice(ids, &[1, ids.len() as i32])
}

fn token_vec(ids: &Array) -> Result<Vec<u32>, Exception> {
    Ok(ids
        .reshape(&[-1])?
        .try_as_slice::<u32>()
        .map_err(|err| Exception::custom(err.to_string()))?
        .to_vec())
}

fn greedy_rows(logits: &Array) -> Result<Vec<u32>, Exception> {
    token_vec(&mlx_rs::argmax_axis!(logits, -1)?)
}
