"""Single-request greedy port of naver-ai/DLoop eval/linear_decode.py (307c8808).

Only the 15 proposed positions produce carriers. Keep each normalized carrier in
KV exactly once, excluding the current anchor. Its slot is shifted left by one
relative to its RoPE position since the initial anchor is absent in the carrier
prefix. All provisional draft slots are overwritten at the next verification.
"""
import json, os, sys
from .worker import width_override

WIDTHS=(16,31,46,61,76,106,151,211,256)

def build_dloop_worker(base):
    m=sys.modules[base.__module__]
    torch=m.torch
    gate=float(os.environ["STEVE_DLOOP"])
    audit=os.getenv("STEVE_DLOOP_AUDIT")=="1"
    log=os.environ.get("STEVE_DLOOP_LOG")
    assert bool(log) != (os.environ.get("STEVE_DLOOP_TIMED") == "1")
    assert not audit or log
    classes={}

    def reserve(x):
        if x is None:return x
        stock=type(x)
        if stock not in classes:
            class Reserved(stock):
                def prepare_for_decode(self,batch):
                    with m.get_spec().override(speculative_num_draft_tokens=128):
                        return super().prepare_for_decode(batch)
            classes[stock]=Reserved
        x.__class__=classes[stock]
        return x

    class Loop(base):
        def _make_next_draft_input_prefill(self,**kw):
            return reserve(super()._make_next_draft_input_prefill(**kw))
        def _make_next_draft_input_decode(self,**kw):
            return reserve(super()._make_next_draft_input_decode(**kw))

        def _maybe_build_draft_sampler(self):
            return None

        def init_cuda_graphs(self):
            super().init_cuda_graphs()
            from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
            from sglang.srt.model_executor.graph_shared_output import GraphSharedOutput
            r=self.model_runner
            assert r.decode_cuda_graph_runner is not None
            self.loop_graphs={16:(r.attn_backend,r.decode_cuda_graph_runner)}
            self.loop_offsets=torch.arange(256,device=self.device,dtype=torch.long)
            spec=m.get_spec()
            # Strong references to both shared output storage pools must survive capture.
            self.orig_out=r.graph_shared_output
            if self.orig_out.max_rows<256:
                r.graph_shared_output=GraphSharedOutput(device=r.device,max_rows=256)
            for w in WIDTHS[1:]:
                with spec.override(**width_override(spec,w)):
                    bak=r.init_new_workspace
                    attn=r._get_attention_backend(init_new_workspace=True)
                    r.init_new_workspace=bak
                    g=DecodeCudaGraphRunner(r,attn_backend=attn,speculative_num_draft_tokens=w)
                    self.loop_graphs[w]=(attn,g)
            print('DLoop graphs ready',list(self.loop_graphs),'gate',gate,'trace',bool(log),flush=True)

        @torch.inference_mode()
        def forward_batch_generation(self,batch,on_publish=None,grammar_barrier=None,pp_proxy_tensors=None):
            if batch.forward_mode.is_extend() or batch.is_extend_in_batch or batch.forward_mode.is_idle():
                return super().forward_batch_generation(batch,on_publish,grammar_barrier,pp_proxy_tensors)
            assert len(batch.reqs)==1 and not self.use_compact_draft_cache and self.draft_kv_ring is None
            assert not batch.has_grammar and not self._need_mamba_verify_commit
            self._join_aux()
            r=self.model_runner
            prefix=batch.seq_lens
            req=batch.reqs[0]
            cpu=batch.seq_lens_cpu
            if cpu is None:cpu=torch.tensor([req.kv.kv_committed_len],dtype=torch.int32)
            positions=prefix.long()+self.loop_offsets
            locs=m.assign_extend_cache_locs_func(req_pool_indices=batch.req_pool_indices,
                req_to_token=r.req_to_token_pool.req_to_token,start_offset=prefix,end_offset=prefix+256,
                batch_size=1,draft_token_num=256,device=self.device)
            def plan(off,w):
                return r.runner_ids.plan(req_pool_indices=batch.req_pool_indices,
                    seq_lens=prefix+off,seq_lens_cpu=cpu+off,write_virtual=locs[off:off+w],read_extent=w)
            ids=torch.full((256,),151669,dtype=torch.long,device=self.device)
            ids[:1].copy_(batch.spec_info.bonus_tokens.view(-1))
            embed=r.model.get_input_embeddings()
            head=r.model.lm_head.weight
            assert head.shape[0]==151936
            scores=[] if log else None
            tail=None
            for j in range(17):
                L=j*15
                off=max(0,L-1)
                block=torch.full((16,),151669,dtype=torch.long,device=self.device)
                block[:1].copy_(ids[L:L+1])
                p=plan(off,16)
                bound=cpu+off+16
                fb=m.ForwardBatch(forward_mode=m.ForwardMode.TARGET_VERIFY,batch_size=1,
                    input_ids=block,req_pool_indices=batch.req_pool_indices,seq_lens=prefix+off,
                    out_cache_loc=locs[off:off+16],seq_lens_sum=int(bound.sum()),
                    seq_lens_cpu=bound,positions=positions[L:L+16],input_embeds=embed(block),
                    spec_algorithm=m.SpeculativeAlgorithm.DFLASH,spec_info=self._draft_block_spec_info,
                    capture_hidden_mode=m.CaptureHiddenMode.NULL,
                    num_token_non_padded=torch.full((),16,dtype=torch.int32,device=self.device) if m.enable_num_token_non_padded() else None,
                    global_num_token_non_padded_cpu=16,can_run_decode_cuda_graph=batch.can_run_decode_cuda_graph)
                p.bind(fb,self.draft_model_runner.runner_ids)
                with m.draft_tp_context(self.draft_parallel_layout):
                    out=self.draft_model_runner.forward(fb)
                assert out.can_run_graph
                h=out.logits_output.hidden_states.reshape(16,-1)[1:]
                z=torch.nn.functional.linear(h,head)
                best,top=z.float().log_softmax(-1).max(dim=-1)
                ids[L+1:L+16].copy_(top)
                value=float(best.sum())
                if scores is not None:
                    scores.append(value)
                if j==16 or gate==0 or value<gate:break
                carry=h[:14] if tail is None else torch.cat([tail,h[:14]])
                n=len(carry)
                tail=h[14:].clone()
                self._append_target_hidden_to_draft_kv_by_loc(target_hidden=carry,projected=True,
                    cache_loc=self._draft_write_ids(p)[:n],positions=positions[off+1:off+1+n])
            actual=L+16
            w=next(v for v in WIDTHS if v>=actual)
            p=plan(0,w)
            batch.out_cache_loc=locs[:w]
            spec=m.get_spec()
            with spec.override(**width_override(spec,w)):
                inp=m.DFlashVerifyInput(draft_token=ids[:w],positions=positions[:w],
                    draft_token_num=w,custom_mask=None,capture_hidden_mode=m.CaptureHiddenMode.FULL,iteration_ids=p)
                backup=r.attn_backend,r.decode_cuda_graph_runner
                r.attn_backend,r.decode_cuda_graph_runner=self.loop_graphs[w]
                old=batch.seq_lens_cpu,batch.seq_lens_sum
                try:
                    batch.seq_lens_cpu=cpu+w
                    batch.seq_lens_sum=int(batch.seq_lens_cpu.sum())
                    fb,_=inp.prepare_for_verify(batch,self.target_worker,defer_metadata_init=False)
                    batch.seq_lens_cpu,batch.seq_lens_sum=old
                    fb.mark_forward_metadata_ready()
                    out=self.target_worker.forward_batch_generation(batch=None,forward_batch=fb,is_verify=True)
                finally:
                    r.attn_backend,r.decode_cuda_graph_runner=backup
                assert out.can_run_cuda_graph
                lo=out.logits_output
                lp=self._target_logits_processor
                if lp is not None and lp.is_deferred_shard(lo.next_token_logits):
                    lo.next_token_logits=lp.finish_deferred_gather(lo.next_token_logits)
                pred=lo.next_token_logits.argmax(-1).view(-1)
                assert pred.numel()==w
                n=(pred[:actual-1]==ids[1:actual]).int().cumprod(0).sum().view(1)
                commit=(n+1).int()
                bonus=pred.gather(0,n.long())
                new=prefix+commit.to(prefix.dtype)
                verify=m.TargetVerify.prepare(batch,logits_output=lo,grammar_tree=None,
                    grammar_barrier=grammar_barrier,watermark_engine=None,watermark_full_mask=False)
                verify.commit(batch,logits_output=lo,accept=m.VerifyAccept(tokens=pred.view(1,w),accept_lens=commit))
            if on_publish is not None:on_publish(new)
            if log is not None:
                entry=dict(rid=req.rid,stages=j+1,w=w,scores=scores)
                if audit:entry.update(ids=ids[:actual].tolist(),pred=pred[:actual].tolist(),commit=int(commit.item()),start=int(prefix.item()))
                if not hasattr(self,'loop_log'):self.loop_log=open(log,'a',buffering=1)
                self.loop_log.write(json.dumps(entry,separators=(',',':'),allow_nan=False)+'\n')
            hidden=lo.hidden_states.reshape(w,-1)
            cache=self._draft_write_ids(p)
            self._append_target_hidden_decode(target_hidden=hidden,cache_loc=cache,
                cache_loc_2d=cache.view(1,w),positions=positions[:w],commit_lens=commit)
            lo.hidden_states=None
            return m.GenerationBatchResult(logits_output=lo,next_token_ids=pred,accept_lens=commit,
                can_run_cuda_graph=True,next_draft_input=self._make_next_draft_input_decode(
                bonus_tokens=bonus,new_seq_lens=new),side_stream_done=self._aux_done if self._aux_pending else None,
                speculative_num_draft_tokens=w,new_seq_lens=new)
    return Loop
