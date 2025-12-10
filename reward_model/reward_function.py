import os
import re
import time
import json
import torch
import random
import logging
import requests
import traceback
import pandas as pd
import concurrent.futures
from sentence_transformers import SentenceTransformer, util

class LLMRewardEvaluator:
    @classmethod
    def from_config(cls, prompt_number, llm_model_number, embedding_model_number=-1, do_rounding=True, reward_threshold=None, config_file="configs.json"):
        # llm_model_list = ["Qwen2.5-72B-Instruct", "Qwen3-32B", "Llama-4-Scout-17B-16E-Instruct", "gpt-oss-120b"]
        llm_model_list = ["Qwen2.5-72B", "Qwen3-32B", "gemma-3-27b-it", "Llama4-Scount-17B-16E", "DeepSeek-V3", "GPT-OSS-120B", "gemini-2.5-pro", "gemini-2.5-flash", "gemini-1.5-pro", "gpt-4o", "gpt-5"]
        embedding_model_list = ["all-MiniLM-L6-v2"]

        if not 0 <= llm_model_number < len(llm_model_list):
            raise ValueError(f"Invalid llm_model_number. Must be between 0 and {len(llm_model_list)-1}.")

        model_name = llm_model_list[llm_model_number]
        config_name = f"Prompt{prompt_number}_{model_name}"
        if embedding_model_number != -1:
            config_name += f"_{embedding_model_list[embedding_model_number]}"

        with open(config_file, 'r', encoding="utf-8") as f:
            all_configs = json.load(f)
        
        if config_name not in all_configs['configs']:
            raise ValueError(f"Config '{config_name}' not found. Available configs: {list(all_configs['configs'].keys())}")
        
        config = all_configs['configs'][config_name]
        api_url = config['api_url']
        api_key = config['api_key']
        model = config['model']
        system_prompt = config['system_prompt']
        is_embedding = config['is_embedding']
        comparison_type = config['comparison_type']
        do_rounding_final = config['has_rounding_option'] and do_rounding

        if do_rounding_final:
            reward_threshold_final = config['reward_threshold'] if reward_threshold is None else reward_threshold
        else:
            reward_threshold_final = 0.5
        
        evaluator = cls(
            api_url=api_url,
            api_key=api_key,
            model=model,
            system_prompt=system_prompt,
            embedding_model=config.get('embedding_model', 'all-MiniLM-L6-v2'),
            weight_rq=config.get('weight_rq', 0.4),
            weight_abstract=config.get('weight_abstract', 0.6),
            examples_path=config.get('examples_path'),
            is_embedding=is_embedding,
            comparison_type=comparison_type,
            do_rounding=do_rounding_final,
            reward_threshold=reward_threshold_final
        )
        
        evaluator.config_name = config_name
        print("="*100)
        print(f"System Prompt: {evaluator.system_prompt}")
        print("="*100)
        print(f"Loaded configuration: {config_name}")
        print(f"Model: {evaluator.model}")
        print(f"API Provider: {evaluator.api_provider}")
        print(f"Is Embedding: {evaluator.is_embedding}")
        print(f"Comparison Type: {evaluator.comparison_type}")
        if evaluator.do_rounding:
            print(f"Do Rounding: {evaluator.do_rounding}")
            print(f"Reward Threshold: {evaluator.reward_threshold}")

        if evaluator.examples_path:
            print(f"Example path: {evaluator.examples_path}")
        if evaluator.is_embedding:
            print(f"Embedding Model: {evaluator.embedding_name}")
        print("="*100)
        return evaluator


    def __init__(self, api_url, api_key, model="Qwen/Qwen2.5-72B-Instruct", system_prompt=None,
                 embedding_model="all-MiniLM-L6-v2", weight_rq=0.4, weight_abstract=0.6, examples_path=None, 
                 is_embedding = False, comparison_type = "abs_vs_idea", do_rounding = True, reward_threshold=0.5):
        
        self.is_embedding = is_embedding
        self.model = model
        self.api_key = api_key
        self.examples_path = examples_path  
        self.comparison_type = comparison_type
        self.config_name = None 
        self.do_rounding = do_rounding
        self.reward_threshold = reward_threshold
        self.all_raw_rewards = []
        self.system_prompt = system_prompt

        if 'gemini' in self.model.lower():
            self.api_provider = 'gemini'
            self.api_url = f"https://generativelanguage.googleapis.com/v1beta/{self.model}:generateContent"
        else:
            self.api_provider = 'openai_compatible'
            self.api_url = api_url.rstrip("/") + "/chat/completions"

        if is_embedding:
            total_weight = weight_rq + weight_abstract
            self.weight_rq = weight_rq / total_weight
            self.weight_abstract = weight_abstract / total_weight
            self.embedding_name = embedding_model
            
            print("Loading embedding model...")
            self.embedding_model = SentenceTransformer(embedding_model)
            if torch.cuda.is_available():
                self.embedding_model = self.embedding_model.to(torch.device("cuda"))
            print(f"Embedding model {embedding_model} loaded on {self.embedding_model.device}.")


        if examples_path and os.path.exists(examples_path) and examples_path != "":
            self._add_examples_to_prompt(examples_path)


    def _add_examples_to_prompt(self, examples_path):
        try:
            k = 1
            df = pd.read_excel(examples_path)
            examples_text = "\n\nBelow are some examples of input Research Question and Abstract and Generated_Idea and output reasoning for each:\n"
            for _, row in df.iterrows():
                abstract = str(row["Abstract"]).strip()
                idea = str(row["GeneratedIdea"]).strip()
                research_question = str(row["research_question"]).strip()
                # reward = int(row["Reward"])
                reasoning=str(row["Reasoning"]).strip()
                examples_text += (
                    f"Sample number {k}\n"
                    f"Research Question:\n{research_question}\n\n"
                    f"Abstract:\n{abstract}\n\n"
                    f"Generated_Idea:\n{idea}\n\n"
                    f"Reasoning:\n{reasoning}\n"
                    f"\n---\n"
                    # f"{{\"reward\": {reward}}}\n"
                )
                k += 1
            self.system_prompt += examples_text
        except Exception as e:
            logging.warning(f"Failed to load example prompts: {e} Examples path: {examples_path}")


    def _get_llm_summary(self, system_prompt, text_to_summarize, max_retries=3):
        prompt = (
            "Summarize the core idea of the following text."
            f"\n\nTEXT:\n---\n{text_to_summarize}\n---\n\nSUMMARY:"
        )

        for attempt in range(max_retries):
            try:
                if self.api_provider == 'gemini':
                    headers = {"Content-Type": "application/json"}
                    payload = {
                        "contents": [{"parts": [{"text": system_prompt + "\n" + prompt}]}],
                        "generationConfig": {"temperature": 0.0}
                    }
                    response = requests.post(
                        f"{self.api_url}?key={self.api_key}",
                        headers=headers,
                        data=json.dumps(payload),
                        timeout=(10, 60)
                    )
                    response.raise_for_status()
                    content = response.json()["candidates"][0]["content"]["parts"][0]["text"]
                elif self.api_provider == 'openai_compatible': 
                    llm_headers = {
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.api_key}"
                    }

                    payload = {
                        "model": self.model,
                        "temperature": 0.0,
                        "stream": False,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt}
                        ]
                    }
                    
                    response = requests.post(
                        self.api_url,
                        headers=llm_headers,
                        data=json.dumps(payload),
                        timeout=(10, 60)
                    )
                    response.raise_for_status()
                    content = response.json()["choices"][0]["message"]["content"]
                else:
                    raise ValueError(f"API provider '{self.api_provider}' is not supported.")

                return content.strip()
            
            except requests.exceptions.RequestException as e:
                print(f"Network error on attempt {attempt+1}/{max_retries}: {e}")
                time.sleep((2 ** attempt) + random.uniform(0, 1))
            except Exception as e:
                print(f"LLM summary failed on attempt {attempt+1}/{max_retries}: {e}")
                time.sleep((2 ** attempt) + random.uniform(0, 1))
        
        logging.error(f"Failed to get summary for text after {max_retries} retries.")
        return None
    
    def evaluate_with_embedding(self, abstract, generated_idea, research_question, max_retries=4):
        summaries = {}
        inputs = {"abstract": abstract, "question": research_question, "idea": generated_idea}

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            future_to_key = {executor.submit(self._get_llm_summary, self.system_prompt, text): key for key, text in inputs.items()}

            for future in concurrent.futures.as_completed(future_to_key):
                key = future_to_key[future]
                try:
                    summaries[key] = future.result()
                except Exception as exc:
                    print(f"{key} generated an exception: {exc}")
                    summaries[key] = None

        summary_abstract = summaries.get("abstract")
        summary_question = summaries.get("question")
        summary_idea = summaries.get("idea")

        if not all([summary_abstract, summary_question, summary_idea]):
            return 0, "Evaluation failed because one or more summaries could not be generated."

        try:
            embeddings = self.embedding_model.encode([summary_idea, summary_question, summary_abstract], convert_to_tensor=True)
            emb_idea, emb_rq, emb_abstract = embeddings[0], embeddings[1], embeddings[2]

            sim_rq = util.cos_sim(emb_idea, emb_rq).item()
            sim_abstract = util.cos_sim(emb_idea, emb_abstract).item()

            raw_reward = (sim_rq * self.weight_rq) + (sim_abstract * self.weight_abstract)
            difference_reward = sim_abstract - sim_rq

            reward = 0
            if 0.6  < raw_reward <= 0.75 and difference_reward > 0.1:
                reward = 1
            if 0.75 < raw_reward <= 0.85 and difference_reward > -0.05:
                reward = 1
            if 0.85 < raw_reward <= 1.0  and difference_reward > -0.2:
                reward = 1

            details = (
                f"Reasoning: Reward based on similarity of LLM-generated summaries.\n\n"
                f"********************\n\n"
                f"Summary abstract: {summary_abstract}\n\n"
                f"********************\n\n"
                f"Summary Question: {summary_question}\n\n"
                f"********************\n\n"
                f"Summary Generated Idea: {summary_idea}\n\n"
                f"********************\n\n"
                f"Similarity To Question: {round(sim_rq, 4)}\n"
                f"Similarity To Abstract: {round(sim_abstract, 4)}\n"
                f"Difference: {round(difference_reward, 4)}\n"
                f"Raw Reward: {round(raw_reward, 4)}\n"
                f"Final Reward: {round(reward, 4)}\n"
            )
            
            return reward, details

        except Exception as e:
            logging.exception(f"Failed to evaluate embeddings: {e}\nResearch Question: {research_question}\nGenerated Idea: {generated_idea}")
            traceback.print_exc()
            return 0, f"Error during embedding similarity calculation: {e}"
        
    def _make_api_call(self, system_prompt, user_prompt, max_retries):
        headers, payload = {}, {}
        
        if self.api_provider == 'gemini':
            headers = {"Content-Type": "application/json"}
            payload = {
                "contents": [{"parts": [{"text": system_prompt + "\n" + user_prompt}]}],
                "generationConfig": {"temperature": 0.0}
            }
            api_url = f"{self.api_url}?key={self.api_key}"
        
        elif self.api_provider == 'openai_compatible':
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }

            payload = {
                "model": self.model,
                "temperature": 0.0,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
            }

            api_url = self.api_url
        
        else:
            raise ValueError(f"API provider '{self.api_provider}' is not supported.")

        attempt = 0
        while True:
            try:
                response = requests.post(
                    api_url, 
                    headers=headers, 
                    data=json.dumps(payload), 
                    timeout=(60, 300)
                )

                if response.status_code != 200:
                    wait_time = (2 ** attempt) + random.uniform(0, 1)
                    logging.warning(f"⚠️ Server error ({response.status_code}). Retrying in {wait_time:.2f}s...")
                    time.sleep(wait_time)
                    attempt += 1
                    continue

                response.raise_for_status()

                if self.api_provider == 'gemini':
                    return True, response.json()["candidates"][0]["content"]["parts"][0]["text"]
                else:
                    return True, response.json()["choices"][0]["message"]["content"]

            except requests.exceptions.RequestException as e:
                wait_time = (2 ** attempt) + random.uniform(0, 1)
                logging.warning(f"⚠️ Network error on attempt {attempt + 1}/{max_retries}: {e}. Retrying in {wait_time:.2f}s...")
                time.sleep(wait_time)
            except Exception as e:
                wait_time = (2 ** attempt) + random.uniform(0, 1)
                logging.exception(f"⚠️ Attempt {attempt+1}/{max_retries} failed: {e}. Retrying in {wait_time:.2f}s..")
                traceback.print_exc()
                time.sleep(2 ** attempt) + random.uniform(0, 1)                      
                
        logging.error("❌ All retry attempts failed.")
        return False, f"API call failed."
        
    def evaluate_without_embedding(self, abstract, generated_idea, research_question, max_retries=4):
        if self.comparison_type == "abs_vs_idea":
            user_prompt = (
                "Evaluate the following example."
                f"Research Question:\n{research_question}\n\n"
                f"Abstract:\n{abstract}\n\n"
                f"Generated Idea:\n{generated_idea}\n\n"
            )
        elif self.comparison_type == "idea_vs_idea":
            user_prompt = (
                "Evaluate the following example."
                f"Research Question:\n{research_question}\n\n"
                f"Paper Idea:\n{abstract}\n\n"
                f"Generated Idea:\n{generated_idea}\n\n"
            ) 
        else:
            raise ValueError(f"Invalid comparison_type '{self.comparison_type}'. Expected 'abs_vs_idea' or 'idea_vs_idea'.")
        
        status, content = self._make_api_call(self.system_prompt, user_prompt, max_retries)
        
        if status == False:
            return 0, content

        matches = re.findall(r'\{[^{}]*"reward"\s*:\s*\d[^{}]*\}', content)
        if matches:
            try:
                reward_json = json.loads(matches[-1])
                return reward_json.get("reward", 0), content
            except json.JSONDecodeError:
                logging.warning(f"Invalid JSON found in response: {matches[-1]}")
                return 0, content + "\nInvalid JSON found in response."
        else:
            logging.warning(f"⚠️ No valid reward JSON found in response.\nResearch Question: {research_question}\nGenerated Idea: {generated_idea}")
            return 0, content + "\nNo valid reward JSON found in response."

    def extract_xml_answer(self, text):
        m = re.search(r"(?i)<reasoning>[\s\S]*?</reasoning>[\s\S]*?<answer>([\s\S]*?)</answer>", text, re.IGNORECASE)
        extracted_idea = m.group(1).strip() if m else ""
        is_matched = 1 if m else 0
        return is_matched, extracted_idea

    def evaluate(self, generated_idea, record, max_retries=4):
        title = record.get("Title", "")
        abstract = record.get("Abstract", "")
        golden_idea = record.get("Idea", "")
        research_question = record.get("research_question", "")
        is_matched, extracted_idea = self.extract_xml_answer(generated_idea)

        if self.comparison_type == "abs_vs_idea":
            paper_idea = abstract
        elif self.comparison_type == "idea_vs_idea":
            paper_idea = golden_idea
        else:
            raise ValueError(f"Invalid comparison_type '{self.comparison_type}'. Expected 'abs_vs_idea' or 'idea_vs_idea'.")

        if not is_matched:
            reward, content = 0, "Pattern not found — make sure both <reasoning> and <answer> tags are present."
            self.all_raw_rewards.append(reward)
        elif self.is_embedding:
            reward, content = self.evaluate_with_embedding(paper_idea, extracted_idea, research_question, max_retries)
            self.all_raw_rewards.append(reward)
            if self.do_rounding:
                reward = 0 if reward < self.reward_threshold else 1
        else:
            reward, content = self.evaluate_without_embedding(paper_idea, extracted_idea, research_question, max_retries)
            self.all_raw_rewards.append(reward)
            if self.do_rounding:
                reward = 0 if reward < self.reward_threshold else 1

        return {
            "title": title,
            "abstract": abstract,
            "golden_idea": golden_idea,
            "research_question": research_question,
            "idea": extracted_idea,
            "reward": reward,
            "completed_output": generated_idea,
            "format": is_matched,
            "idea": extracted_idea,
            "accuracy": reward,
            "content": content
        }
    

    def evaluate_all_data(self, input_path, output_path, title_col="title", abstract_col="Abstract", paper_idea_col="AbstractIdea", generated_idea_col="GeneratedIdea", rq_col="research_question", max_retries=4):
        df = pd.read_excel(input_path)
        rewards, contents = [], []

        for index, row in df.iterrows():
            # stop_point = 0
            # if (index == stop_point): 
            #     rewards = rewards + [i%2 for _ in range(len(df)-index)]
            #     contents = contents + ["Empty" for _ in range(len(df)-index)]
            #     break

            extracted_idea = str(row[generated_idea_col])
            generated_idea = f"<reasoning> The Reasoning </reasoning> <answer> {extracted_idea} </answer>"

            title = str(row[title_col]).strip()
            abstract = str(row[abstract_col]).strip()
            research_question = str(row[rq_col]).strip()

            if self.comparison_type == "abs_vs_idea":
                golden_idea = ""
            elif self.comparison_type == "idea_vs_idea":
                golden_idea = str(row[paper_idea_col])
            else:
                raise ValueError(f"Invalid comparison_type '{self.comparison_type}'. Expected 'abs_vs_idea' or 'idea_vs_idea'.")

            input_record = {
                "Title": title, 
                "Abstract": abstract, 
                "Idea": golden_idea, 
                "research_question": research_question
            }

            print(f"Evaluating row {index + 1}/{len(df)}...")

            if golden_idea == "nan" and self.comparison_type == "idea_vs_idea":
                reward, content = -1, "No Abstract Idea Found"
            elif abstract == "nan" and self.comparison_type == "abs_vs_idea":
                reward, content = -1, "No Abstract Idea Found"
            else:
                evaluation_output = self.evaluate(generated_idea, input_record, max_retries)
                reward, content = evaluation_output["accuracy"], evaluation_output["content"]
                if self.do_rounding:
                    reward = 0 if reward < self.reward_threshold else 1

            print(f"✅ Result: {reward}")
            rewards.append(reward)
            contents.append(content)

            time.sleep(0.1)

        df["Reward"] = rewards
        df["Content"] = contents
        df.to_excel(output_path, index=False)
        print(f"\n✅ All done. Results saved to '{output_path}'")



if __name__ == "__main__":
    # llm_model_list = ["Qwen2.5-72B", "Qwen3-32B", "gemma-3-27b-it", "Llama4-Scount-17B-16E", "DeepSeek-V3", "GPT-OSS-120B", "gemini-2.5-pro", "gemini-2.5-flash", "gemini-1.5-pro", "gpt-4o", "gpt-5"]
    # embedding_model_list = ["all-MiniLM-L6-v2"]
    # llm_model_number and embedding_model_number start from 0 as above two lists 
    # (if you don't want embedding model, don't pass it's index)

    # prompt_number starts from 1 and follows the numbering in the sheets.  
    # The number of prompts in configs.json depends on the prompt type:  
    #   - For "abs_vs_idea": the prompt number in configs.json must be equal to the number of prompts listed in the "abs_vs_idea" sheet.  
    #   - For "idea_vs_idea": the prompt number in configs.json must be equal to 100 plus the number of prompts listed in the "idea_vs_idea" sheet.  
    # Note: in the "abs_vs_idea" sheet, prompts 5 and 6 are omitted.  

    try:
        evaluator = LLMRewardEvaluator.from_config(
            prompt_number=21,
            llm_model_number=4,
            # embedding_model_number=0, # pass it only if you want to use embedding
            do_rounding = True,
            reward_threshold = None,
            config_file="configs.json"
        )

        input_record_example = {
            "Title": "Your Title", 
            "Abstract": "Your Abstract", 
            "Idea": "Your Golden Idea", 
            "research_question": "Your Research Question"
        }

        generated_idea_example = "<reasoning> Your reasoning </reasoning> <answer> Your Generated Idea </answer>"

        evaluation_output = evaluator.evaluate(generated_idea=generated_idea_example, record=input_record_example)

        print(f"Extracted Idea: {evaluation_output['idea']}")
        print(f"Format Reward: {evaluation_output['format']}")
        print(f"Accuracy Reward: {evaluation_output['accuracy']}")
        print(f"Content: {evaluation_output['content']}")

        # evaluator.evaluate_all_data(
        #     input_path="Path to Input Data", 
        #     output_path="Path to Save Output", 
        #     title_col="title",
        #     abstract_col="Abstract", 
        #     aper_idea_col="AbstractIdea", 
        #     generated_idea_col="GeneratedIdea", 
        #     rq_col="research_question",
        # )

        # print(f"All Rewards: {evaluator.all_raw_rewards}")

    except ValueError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()



