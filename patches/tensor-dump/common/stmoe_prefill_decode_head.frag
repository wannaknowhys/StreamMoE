    // StreamMoE export: the LM head must produce logits for EVERY prefill token
    // so exported embd/logits cover the whole sequence with no gaps. The server
    // only marks the last token; force the whole prefill batch's output flag on
    // here (before balloc derives n_outputs / out_ids from it). Decode batches
    // are single-token and left alone to keep server-side sampling working.
    if (export_active && batch_inp.tokens.size() > 1) {
        for (auto & tok : const_cast<llama_batch_ext &>(batch_inp).tokens) {
            tok.output = true;
        }
    }
    // StreamMoE: capture the input token ids directly from the batch (host
    // array, reliable) so the exported sequence matches embd pos 1:1 - the
    // graph inp_tokens buffer is not host-readable after compute.
    if (export_active && !batch_inp.tokens.empty()) {
        for (const auto & tok : batch_inp.tokens) {
            if (tok.id != LLAMA_TOKEN_NULL) {
                export_tokens.push_back(tok.id);
            }
        }
    }
