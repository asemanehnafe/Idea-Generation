import json
import requests
import pandas as pd
import time
import re
import os
import traceback
import concurrent.futures
import logging


class IdeaRewardFn:
    def __init__(self, evaluator, records_list, tokenizer, output_path):
        self.evaluator = evaluator
        self.records_list = records_list
        self.tokenizer = tokenizer
        self.output_path = output_path
        
        # Initialize results structure
        self.results = {}
        # Add loss tracking
        self.losses = {}
        
        if os.path.exists(output_path):
            with open(output_path, "r", encoding="utf-8") as fp:
                otuput_file = json.load(fp)
                self.losses = otuput_file["losses"]
                
                epochs = otuput_file["epochs"]
                self.results = {}
                for e, papers in epochs.items():
                    self.results[e] = {}
                    for paper in papers:
                        self.results[e][paper["title of paper"]] = paper

    def set_epoch(self, epoch: int):
        self.current_epoch = str(epoch)
        if self.current_epoch not in self.results:
            self.results[self.current_epoch] = {}
        if self.current_epoch not in self.losses:
            self.losses[self.current_epoch] = []
            
    def record_loss(self, step: int, loss: float):
        epoch = getattr(self, "current_epoch", "0")
        self.losses.setdefault(epoch, []).append({"step": step,
                                                  "loss": float(loss)})
    
    def evaluate_batch(self, generated_texts, record_id, max_workers=32):
        records = [self.records_list[record_id[idx]] for idx in range(len(generated_texts))]    
        results = [0.0] * len(generated_texts)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(generated_texts))) as executor:
            future_to_idx = {}
            for i, gen_text in enumerate(generated_texts):
                future = executor.submit(self.evaluator.evaluate, gen_text, records[i])
                future_to_idx[future] = i
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()

        return results
        
    def __call__(self, prompts, completions, record_id, **kwargs):
        if not hasattr(self, "current_epoch"):
            logging.error(f"Must call set_epoch before reward_fn.\nPrompts: {prompts}\nCompletions: {completions}")
            raise RuntimeError("Must call set_epoch before reward_fn")
        
        epoch_map = self.results[self.current_epoch]
        advantage = kwargs.get("advantage", 0.0)
        generated_texts = [gen[0]['content'] for gen in completions]
        batch_results = self.evaluate_batch(generated_texts, record_id)
            
        for res in batch_results:
            token_count = len(self.tokenizer.tokenize(res['completed_output']))
            title = res['title']
            if title not in epoch_map:
                epoch_map[title] = {"title of paper": title, "abstract": res['abstract'], "research question": res['research_question'], "generated_ideas": []}
            
            epoch_map[title]["generated_ideas"].append({
                "generated_idea": res['idea'],
                "reward": res['reward'],
                "judge_reasoning": res['content'],
                "number_of_completed_output_tokens": token_count,
            })
        
        # Save results with losses
        out = {
            "epochs": {e: list(papers.values()) for e, papers in self.results.items()},
            "losses": self.losses
        }
        with open(self.output_path, "w", encoding="utf-8") as fp:
            json.dump(out, fp, ensure_ascii=False, indent=4)
        
        return [res['accuracy'] for res in batch_results]
        # return [res['accuracy']+res['format'] for res in batch_results]
    

# if __name__ == "__main__":
#     evaluator = LLMRewardEvaluator(
#         api_url="https://gw.ai-platform.ir/v1",
#         api_key="hTQSRchoqsaXBEtFp4tG994VgvCVEaoBDuYTPUZTbYdhMFQ4Rc31xYWoHkRfxTAB",
#         examples_path="/home/moein_salimi/users/Asemaneh/idea-generation/CLEANED/data/idea_kshots_with_qustions_and_reasoning.xlsx",\
#         model="Qwen/Qwen2.5-72B-Instruct"
#     )
#     evaluator.evaluate(abstract='Extracting temporally extended skills can significantly improve the efficiency of reinforcement learning (RL) by breaking down complex decision-making problems with sparse rewards into simpler subtasks and enabling more effective credit assignment. However, existing abstraction methods either discover skills in an unsupervised manner, which often lacks semantic information and leads to erroneous or scattered skill extraction results, or require substantial human intervention. In this work, we propose to leverage the extensive knowledge in pretrained Vision-Language Models (VLMs) to progressively guide the latent space after vector quantization to be more semantically meaningful through relabeling each skill. This approach, termed Vision-language model guided Temporal Abstraction (VanTA), facilitates the discovery of more interpretable and task-relevant temporal segmentations from offline data without the need for extensive manual intervention or heuristics. By leveraging the rich information in VLMs, our method can significantly outperform existing offline RL approaches that depend only on limited training data. From a theory perspective, we demonstrate that stronger internal sequential correlations within each sub-task, induced by VanTA, effectively reduces suboptimality in policy learning. We validate the effectiveness of our approach through extensive experiments on diverse environments, including Franka Kitchen, Minigrid, and Crafter. These experiments show that our method surpasses existing approaches in long-horizon offline reinforcement learning scenarios with both proprioceptive and visual observations.', \
#                        generated_idea='Design a reinforcement learning framework that uses semantic temporal abstraction to enable efficient skill discovery in complex event data.',
#                        research_question='How can semantic temporal abstraction be enhanced in reinforcement learning to enable efficient skill discovery with minimal human intervention?')