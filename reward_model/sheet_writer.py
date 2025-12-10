import os
import re
import time
import json
import random
import logging
import gspread
import traceback
import numpy as np
import pandas as pd
from tqdm import tqdm
import concurrent.futures
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from reward_function import LLMRewardEvaluator
from google.auth.transport.requests import Request
from google.oauth2.service_account import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.oauth2.credentials import Credentials as Credentials_2
from gspread_dataframe import get_as_dataframe, set_with_dataframe
from gspread.exceptions import SpreadsheetNotFound, WorksheetNotFound



class GoogleSheetsWriter:
    def __init__(self, evaluator):
        self.evaluator = evaluator
    
    def _authenticate(self, client_secret_file="client_secret.json"):
        scopes = [
            "https://www.googleapis.com/auth/drive",
            "https://www.googleapis.com/auth/spreadsheets"
        ]
        creds = None
        if os.path.exists("token.json"):
            creds = Credentials_2.from_authorized_user_file("token.json", scopes)
        
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(client_secret_file, scopes)
                creds = flow.run_local_server(port=0)
            
            with open("token.json", "w") as token:
                token.write(creds.to_json())
        return creds
    
    def find_or_create_sheet_in_folder(self, folder_url, sheet_name, client_secret_file="client_secret.json"):
        try:
            creds = self._authenticate(client_secret_file)
            service = build("drive", "v3", credentials=creds)
            
            folder_id_match = re.search(r'folders/([a-zA-Z0-9_-]+)', folder_url)
            if not folder_id_match:
                print("ERROR: Invalid Google Drive folder URL.")
                return None
            folder_id = folder_id_match.group(1)

            query = f"name = '{sheet_name}' and mimeType = 'application/vnd.google-apps.spreadsheet' and '{folder_id}' in parents and trashed = false"
            response = service.files().list(q=query, spaces='drive', fields='files(id, name)').execute()
            files = response.get('files', [])

            if files:
                spreadsheet_id = files[0]['id']
                print(f"Found existing sheet: '{sheet_name}'")
                return f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}"
            else:
                print(f"Sheet '{sheet_name}' not found. Creating a new one...")
                file_metadata = {
                    'name': sheet_name,
                    'mimeType': 'application/vnd.google-apps.spreadsheet',
                    'parents': [folder_id]
                }
                spreadsheet = service.files().create(body=file_metadata, fields='id').execute()
                spreadsheet_id = spreadsheet.get('id')
                print(f"Successfully created new sheet: '{sheet_name}'")
                return f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}"

        except HttpError as error:
            print(f"An error occurred: {error}")
            return None
        except FileNotFoundError:
            print(" ERROR: 'client_secret.json' not found. Please create it in the Google Cloud Console.")
            return None
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            traceback.print_exc()
            return None
    
    def open_sheet(self, google_sheet_url, credentials_file="credentials.json"):
        spreadsheet = None
        try:
            scopes = [
                "https://www.googleapis.com/auth/spreadsheets",
                "https://www.googleapis.com/auth/drive"
            ]
            creds = Credentials.from_service_account_file(credentials_file, scopes=scopes)
            client = gspread.authorize(creds)

            spreadsheet = client.open_by_url(google_sheet_url)
                        
        except FileNotFoundError:
            print(f"ERROR: Credentials file not found at {credentials_file}.")
        except gspread.exceptions.SpreadsheetNotFound:
            print("ERROR: The specified Google Sheet could not be found. Check URL.")
        except ValueError as e:
            print(f"ERROR: {e}")
        except Exception as e:
            print(f"An unexpected error occurred during backup: {e}")
            traceback.print_exc()
        
        return spreadsheet
        

    def backup_sheet_to_local(self, google_sheet_url, backup_folder_name="backups", credentials_file="credentials.json"):
        try:
            spreadsheet = self.open_sheet(google_sheet_url, credentials_file)
            if spreadsheet is None:
                raise ValueError("google sheet URL must be provided.")

            os.makedirs(backup_folder_name, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            safe_sheet_name = "".join(c for c in spreadsheet.title if c.isalnum() or c in (" ", "_")).rstrip()
            file_name = f"{safe_sheet_name}_backup_{timestamp}.xlsx"
            output_path = os.path.join(backup_folder_name, file_name)

            print(f"Backing up google sheet: {safe_sheet_name}")
            with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
                for worksheet in spreadsheet.worksheets():
                    print(f"  -> Backing up sheet: {worksheet.title}")
                    try:
                        data = worksheet.get_all_values()
                        if not data:
                            df = pd.DataFrame()
                        else:
                            df = pd.DataFrame(data[1:], columns=data[0])                        
                        df.to_excel(writer, sheet_name=worksheet.title, index=False)
                    except Exception as e:
                        print(f"  ⚠️ Could not back up sheet {worksheet.title}. Reason: {e}")

        except FileNotFoundError:
            print(f"ERROR: Credentials file not found at {credentials_file}.")
        except gspread.exceptions.SpreadsheetNotFound:
            print("ERROR: The specified Google Sheet could not be found. Check the URL.")
        except ValueError as e:
            print(f"ERROR: {e}")
        except Exception as e:
            print(f"An unexpected error occurred during backup: {e}")
            traceback.print_exc()


    def read_data_from_sheet(self,  google_sheet_url,  input_worksheet_name="Dataset", credentials_file="credentials.json"):
          
        spreadsheet = self.open_sheet(google_sheet_url, credentials_file)
        if spreadsheet is None:
            raise SpreadsheetNotFound("Google sheet URL must be provided.")

        input_worksheet = spreadsheet.worksheet(input_worksheet_name)        
        return spreadsheet, get_as_dataframe(input_worksheet)


    def copy_sheet_to_another_spreadsheet_without_formatting(self, source_url, dest_url, sheet_to_copy_name, new_sheet_name, credentials_file="credentials.json"):
        try:
            source_spreadsheet = self.open_sheet(source_url, credentials_file)
            dest_spreadsheet = self.open_sheet(dest_url, credentials_file)
            
            source_worksheet = source_spreadsheet.worksheet(sheet_to_copy_name)
            all_data = source_worksheet.get_all_values()
            
            try:
                dest_spreadsheet.worksheet(new_sheet_name)
                return None
            except gspread.exceptions.WorksheetNotFound:
                pass

            new_worksheet = dest_spreadsheet.add_worksheet(title=new_sheet_name, rows=len(all_data), cols=len(all_data[0]))
            new_worksheet.update(range_name='A1', values=all_data)

            return new_worksheet
            
        except FileNotFoundError:
            print("ERROR: 'credentials.json' not found. Please ensure it's in the same directory.")
        except gspread.exceptions.SpreadsheetNotFound:
            print("ERROR: A spreadsheet could not be found. Please check your URLs.")
        except gspread.exceptions.WorksheetNotFound:
            print(f"ERROR: The sheet '{sheet_to_copy_name}' was not found in the source spreadsheet.")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")

        return None
    
    def copy_sheet_to_another_spreadsheet_with_formatting(self, source_url, dest_url, sheet_to_copy_name, new_sheet_name, credentials_file="credentials.json"):
        try:
            source_spreadsheet = self.open_sheet(source_url, credentials_file)
            dest_spreadsheet = self.open_sheet(dest_url, credentials_file)
            
            source_worksheet = source_spreadsheet.worksheet(sheet_to_copy_name)
            copied_sheet_properties = source_worksheet.copy_to(dest_spreadsheet.id)
            
            newly_copied_sheet = dest_spreadsheet.worksheet(copied_sheet_properties['title'])
            newly_copied_sheet.update_title(new_sheet_name)

            return newly_copied_sheet

        except FileNotFoundError:
            print(f"ERROR: '{credentials_file}' not found.")
        except (SpreadsheetNotFound, WorksheetNotFound) as e:
            print(f"ERROR: Could not find a spreadsheet or worksheet. Details: {e}")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
        
        return None
   
    def safe_get_worksheet(self, spreadsheet, name, max_retries=4):
        for attempt in range(max_retries):
            try:
                return spreadsheet.worksheet(name)
            except Exception as e:
                print(f"Failed to fetch worksheet {name} (attempt {attempt+1}): {e}")
                if attempt < max_retries - 1:
                    time.sleep((2 ** attempt) + random.uniform(0, 1))
                else:
                    raise

    def write_results_to_sheet(
        self,
        df,
        rewards,
        contents,
        update_cols,
        strategy_name,
        spreadsheet_dataset,
        dataset_google_sheet_url,
        output_google_sheet_url, 
        input_worksheet_name="Dataset",
        output_worksheet_name="Sheet1",
        name_to_display="ResultPrompt",
        credentials_file="credentials.json",
        save_to_local=True,
        results_folder="output_results"
    ):
                
        reward_tag = " (Reward)"
        content_tag = " (Content)"
        output_df = pd.DataFrame()
        found_model_reward = False
        found_model_content = False
        found_output_worksheet = False

        try:
            spreadsheet = self.open_sheet(output_google_sheet_url, credentials_file)
            if spreadsheet is None:
                raise SpreadsheetNotFound("Google sheet URL must be provided.")
            
            delete_empty_worksheet = False
            to_be_deleted_worksheet_name = "to_be_deleted_worksheet"
            try:
                output_worksheet = spreadsheet.worksheet(output_worksheet_name)
                new_df = get_as_dataframe(output_worksheet)
                found_output_worksheet = True
                if new_df.empty:
                    print(f"Sheet '{output_worksheet_name}' found but is empty. Recreating from template.")
                    output_worksheet.update_title(to_be_deleted_worksheet_name)
                    delete_empty_worksheet = True
                    found_output_worksheet = False
                    raise gspread.exceptions.WorksheetNotFound
                # output_worksheet.clear() 
            except gspread.exceptions.WorksheetNotFound:
                output_worksheet = self.copy_sheet_to_another_spreadsheet_with_formatting(dataset_google_sheet_url, output_google_sheet_url, input_worksheet_name, output_worksheet_name)
                new_df = get_as_dataframe(output_worksheet)
                output_worksheet.clear()
                if delete_empty_worksheet: 
                    to_be_deleted_worksheet = spreadsheet.worksheet(to_be_deleted_worksheet_name)
                    spreadsheet.del_worksheet(to_be_deleted_worksheet)
                print(f"Sheet {output_worksheet_name} not found. Created a new one.")

            
            if len(df) < len(new_df):
                additional_rows = pd.DataFrame(np.nan, index=range(len(new_df) - len(df)), columns=df.columns)
                df = pd.concat([df, additional_rows], ignore_index=True)
            elif len(df) > len(new_df):
                additional_rows = pd.DataFrame(np.nan, index=range(len(df) - len(new_df)), columns=new_df.columns)
                new_df = pd.concat([new_df, additional_rows], ignore_index=True)

            extra_cols = ["Moein", "Babak", "Fateme", "Maryam", "Fatemeh", "Danial", "Amin", "Mahdi", "FLEISS_KAPPA"]
            for col in new_df.columns:
                if (col in update_cols):
                    output_df[col] = df[col]                 
                elif (col == strategy_name + reward_tag):
                    output_df[col] = rewards
                    found_model_reward = True
                elif (col == strategy_name + content_tag):
                    output_df[col] = contents
                    found_model_content = True
                elif(col != "Note" and col not in extra_cols):
                    output_df[col] = new_df[col]

            if not found_model_reward or not found_model_content:
                output_df[strategy_name + reward_tag] = rewards
                output_df[strategy_name + content_tag] = contents

            if "Note" in new_df.columns and found_output_worksheet is True:
                output_df["Note"] = new_df["Note"]
            else:
                output_df["Note"] = ""

            if save_to_local and output_df is not None:
                try:
                    os.makedirs(results_folder, exist_ok=True)
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    
                    safe_name = re.sub(r'[^a-zA-Z0-9_-]', '', name_to_display)
                    filename = f"{output_worksheet_name}_{safe_name}_{timestamp}.xlsx"
                    filepath = os.path.join(results_folder, filename)
                    
                    output_df.to_excel(filepath, index=False)
                    print(f"Successfully saved results to Excel: {filepath}")
                except Exception as e:
                    print(f"ERROR: Could not save results to Excel. Reason: {e}")

            set_with_dataframe(output_worksheet, output_df)

            try:
                config_sheet = self.safe_get_worksheet(spreadsheet_dataset, "Config")
            except gspread.exceptions.WorksheetNotFound:
                config_sheet = spreadsheet_dataset.add_worksheet(title="Config", rows="1000", cols="3")
                values_to_write = [["Display Name", "URL", "Source Sheet Name (Optional)"]]
                config_sheet.update(range_name='A1', values=values_to_write)
                config_sheet.format('A1:C1', {"textFormat": {"bold": True}})
            
            existing_names = config_sheet.col_values(1)
            existing_urls = config_sheet.col_values(2)
            if name_to_display not in existing_names or output_google_sheet_url not in existing_urls:
                config_sheet.append_row([name_to_display, output_google_sheet_url, output_worksheet_name])

            print(f"{output_worksheet_name} added to the Config sheet.")

        except FileNotFoundError:
            print(f"ERROR: Credentials file not found at {credentials_file}.")
        except gspread.exceptions.SpreadsheetNotFound:
            print("ERROR: The specified Google Sheet could not be found. Check the name or URL.")
        except ValueError as e:
            print(f"ERROR: {e}")
        except Exception as e:
            print(f"An unexpected error occurred during backup: {e}")
            traceback.print_exc()


    def evaluate_all_data_to_sheet_series(
        self, 
        dataset_google_sheet_url, 
        outputs_folder_url,
        output_google_sheet_name,  
        input_worksheet_name="Dataset",
        output_worksheet_name="Sheet1",
        name_to_display="ResultPrompt",
        credentials_file="credentials.json",

        title_col = "title",
        abstract_col="Abstract", 
        paper_idea_col="AbstractIdea",
        rq_col="ResearchQuestion",
        generated_idea_col="GeneratedIdea", 
        added_by_col="AddedBy",
        human_reward_col= "Majority",

        do_backup=True,
        backup_folder_name="backups",
        save_to_local=True,
        results_folder="output_results",
        max_retries=4
    ):

        rewards, contents = [], []
        output_google_sheet_url = self.find_or_create_sheet_in_folder(outputs_folder_url, output_google_sheet_name)
        update_cols = [title_col, abstract_col, rq_col, generated_idea_col, added_by_col, paper_idea_col, human_reward_col]
        strategy_name = f"{self.evaluator.model.split('/')[-1]} + {self.evaluator.embedding_name}" if self.evaluator.is_embedding else f"{self.evaluator.model.split('/')[-1]}"

        try:
            if (do_backup):
                print("Starting backup process...")
                self.backup_sheet_to_local(dataset_google_sheet_url, backup_folder_name, credentials_file)
                self.backup_sheet_to_local(output_google_sheet_url, backup_folder_name, credentials_file)
                print(f"Backup successful! File saved.")

            print(f"Reading Data from sheet {input_worksheet_name}...")
            spreadsheet_dataset, df = self.read_data_from_sheet(dataset_google_sheet_url, input_worksheet_name, credentials_file)
            print(f"Successfully accessed {input_worksheet_name}.")
            
            print(f"Found {len(df)} rows to process.")
            for index, row in df.iterrows():
                # stop_point = 0
                # if (index == stop_point): 
                #     rewards = rewards + [i%2 for i in range(len(df)-index)]
                #     contents = contents + ["Empty" for _ in range(len(df)-index)]
                #     break

                extracted_idea = str(row[generated_idea_col])
                generated_idea = f"<reasoning> The Reasoning </reasoning> <answer> {extracted_idea} </answer>"

                title = str(row[title_col]).strip()
                abstract = str(row[abstract_col]).strip()
                research_question = str(row[rq_col]).strip()

                if self.evaluator.comparison_type == "abs_vs_idea":
                    golden_idea = ""
                elif self.evaluator.comparison_type == "idea_vs_idea":
                    golden_idea = str(row[paper_idea_col])
                else:
                    raise ValueError(f"Invalid comparison_type '{self.evaluator.comparison_type}'. Expected 'abs_vs_idea' or 'idea_vs_idea'.")

                input_record = {
                    "Title": title, 
                    "Abstract": abstract, 
                    "Idea": golden_idea, 
                    "research_question": research_question
                }

                print(f"Evaluating row {index + 1}/{len(df)}...")

                if golden_idea == "nan" and self.evaluator.comparison_type == "idea_vs_idea":
                    reward, content = -1, "No Abstract Idea Found"
                elif abstract == "nan" and self.evaluator.comparison_type == "abs_vs_idea":
                    reward, content = -1, "No Abstract Idea Found"
                else:
                    evaluation_output = self.evaluator.evaluate(generated_idea, input_record, max_retries)
                    reward, content = evaluation_output["accuracy"], evaluation_output["content"]
                    if self.evaluator.do_rounding:
                        reward = 0 if reward < self.evaluator.reward_threshold else 1

                print(content)
                print(f"✅ Result: {reward}")
                print("="*50)

                rewards.append(reward)
                contents.append(content)
                time.sleep(0.1)

            print(f"Writing results to sheet {output_worksheet_name}...")
            self.write_results_to_sheet(df, rewards, contents, update_cols, strategy_name, spreadsheet_dataset, dataset_google_sheet_url, output_google_sheet_url, input_worksheet_name, output_worksheet_name, name_to_display, credentials_file, save_to_local, results_folder)
            print(f"All done. Results saved to {output_worksheet_name}")

        except FileNotFoundError:
            print(f"ERROR: Credentials file not found at {credentials_file}.")
        except gspread.exceptions.SpreadsheetNotFound:
            print(f"ERROR: Google Sheet with {dataset_google_sheet_url} URL not found.")
        except ValueError as e:
            print(f"ERROR: {e}")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            traceback.print_exc()

    def _process_row(self, row, max_retries=4):
        extracted_idea = str(row.get(self.generated_idea_col, ""))
        generated_idea = f"<reasoning> The Reasoning </reasoning> <answer> {extracted_idea} </answer>"

        title = str(row.get(self.title_col, "")).strip()
        abstract = str(row.get(self.abstract_col, "")).strip()
        research_question = str(row.get(self.rq_col, "")).strip()

        if self.evaluator.comparison_type == "abs_vs_idea":
            golden_idea = ""
        elif self.evaluator.comparison_type == "idea_vs_idea":
            golden_idea = str(row.get(self.paper_idea_col, ""))
        else:
            return -1, f"Invalid comparison_type '{self.evaluator.comparison_type}'. Expected 'abs_vs_idea' or 'idea_vs_idea'."

        input_record = {
            "Title": title,
            "Abstract": abstract,
            "Idea": golden_idea,
            "research_question": research_question
        }

        if golden_idea == "nan" and self.evaluator.comparison_type == "idea_vs_idea":
            reward, content = -1, "No Abstract Idea Found"
        elif abstract == "nan" and self.evaluator.comparison_type == "abs_vs_idea":
            reward, content = -1, "No Abstract Found"
        else:
            evaluation_output = self.evaluator.evaluate(generated_idea, input_record, max_retries)
            reward, content = evaluation_output["accuracy"], evaluation_output["content"]
            if self.evaluator.do_rounding:
                reward = 0 if reward < self.evaluator.reward_threshold else 1
        
        return reward, content
     
    def evaluate_all_data_to_sheet_parallel(
        self, 
        dataset_google_sheet_url, 
        outputs_folder_url,
        output_google_sheet_name, 
        input_worksheet_name="Dataset",
        output_worksheet_name="Sheet1",
        name_to_display="ResultPrompt",
        credentials_file="credentials.json",

        title_col = "title",
        abstract_col="Abstract", 
        paper_idea_col="AbstractIdea",
        rq_col="ResearchQuestion",
        generated_idea_col="GeneratedIdea", 
        added_by_col="AddedBy",
        human_reward_col= "Majority",

        do_backup=True,
        backup_folder_name="backups",
        save_to_local=True,
        results_folder="output_results",
        max_retries=4,
        max_workers=32
    ):

        self.rq_col = rq_col
        self.title_col = title_col
        self.abstract_col = abstract_col
        self.paper_idea_col = paper_idea_col
        self.generated_idea_col = generated_idea_col
        output_google_sheet_url = self.find_or_create_sheet_in_folder(outputs_folder_url, output_google_sheet_name)
        update_cols = [title_col, abstract_col, rq_col, generated_idea_col, added_by_col, paper_idea_col, human_reward_col]
        strategy_name = f"{self.evaluator.model.split('/')[-1]} + {self.evaluator.embedding_name}" if self.evaluator.is_embedding else f"{self.evaluator.model.split('/')[-1]}"

        try:
            if (do_backup):
                print("Starting backup process...")
                self.backup_sheet_to_local(dataset_google_sheet_url, backup_folder_name, credentials_file)
                self.backup_sheet_to_local(output_google_sheet_url, backup_folder_name, credentials_file)
                print(f"Backup successful! File saved.")

            print(f"Reading Data from sheet {input_worksheet_name}...")
            spreadsheet_dataset, df = self.read_data_from_sheet(dataset_google_sheet_url, input_worksheet_name, credentials_file)
            rewards, contents = [None] * len(df), [None] * len(df)
            print(f"Successfully accessed {input_worksheet_name}.")
            
            print(f"Found {len(df)} rows to process with {max_workers} parallel workers.")
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_index = {executor.submit(self._process_row, row, max_retries): index for index, row in df.iterrows()}

                for future in tqdm(concurrent.futures.as_completed(future_to_index), total=len(df), desc="Evaluating Rows"):
                    index = future_to_index[future]
                    try:
                        reward, content = future.result()
                        rewards[index] = reward
                        contents[index] = content
                    except Exception as exc:
                        print(f"Row {index} generated an exception: {exc}")
                        rewards[index] = -1
                        contents[index] = f"Error: {exc}"

            print(f"Writing results to sheet {output_worksheet_name}...")
            self.write_results_to_sheet(df, rewards, contents, update_cols, strategy_name, spreadsheet_dataset, dataset_google_sheet_url, output_google_sheet_url, input_worksheet_name, output_worksheet_name, name_to_display, credentials_file, save_to_local, results_folder)
            print(f"All done. Results saved to {output_worksheet_name}")

        except FileNotFoundError:
            print(f"ERROR: Credentials file not found at {credentials_file}.")
        except gspread.exceptions.SpreadsheetNotFound:
            print(f"ERROR: Google Sheet with {dataset_google_sheet_url} URL not found.")
        except ValueError as e:
            print(f"ERROR: {e}")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            traceback.print_exc()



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
            prompt_number=22,
            llm_model_number=5,
            # embedding_model_number=0, # pass it only if you want to use embedding
            do_rounding = True,
            reward_threshold = None,
            config_file="configs.json"
        )

        sheet_writer = GoogleSheetsWriter(evaluator=evaluator)



        # sheet_writer.evaluate_all_data_to_sheet_series(
        #     dataset_google_sheet_url="https://docs.google.com/spreadsheets/d/14gJ4CmeI0Oz8wzebRHOkbgid2ouzncGX4rCyqsmfJLI/edit?gid=1619989800#gid=1619989800", 
        #     outputs_folder_url="https://drive.google.com/drive/folders/1WQmFMmU6IP4oxxRYB-H4WWqPVtTsjaWB", 
        #     output_google_sheet_name="ResultPrompt No.",
        #     input_worksheet_name="Dataset",
        #     output_worksheet_name="Sheet1",
        #     name_to_display="ResultPrompt No.",
        #     credentials_file="credentials.json",

        #     title_col = "title",
        #     abstract_col="Abstract", 
        #     paper_idea_col="AbstractIdea",
        #     rq_col="ResearchQuestion",
        #     generated_idea_col="GeneratedIdea", 
        #     added_by_col="AddedBy",
        #     human_reward_col= "Majority",

        #     do_backup=False,
        #     backup_folder_name="backups",
        #     save_to_local=False,
        #     results_folder="output_results",
        #     max_retries=4
        # )



        sheet_writer.evaluate_all_data_to_sheet_parallel(
            dataset_google_sheet_url="https://docs.google.com/spreadsheets/d/14gJ4CmeI0Oz8wzebRHOkbgid2ouzncGX4rCyqsmfJLI/edit?gid=1619989800#gid=1619989800", 
            outputs_folder_url="https://drive.google.com/drive/folders/1WQmFMmU6IP4oxxRYB-H4WWqPVtTsjaWB", 
            output_google_sheet_name="ResultPrompt No.",
            input_worksheet_name="Dataset",
            output_worksheet_name="Sheet1",
            name_to_display="ResultPrompt No.",
            credentials_file="credentials.json",

            title_col = "title",
            abstract_col="Abstract", 
            paper_idea_col="AbstractIdea",
            rq_col="ResearchQuestion",
            generated_idea_col="GeneratedIdea", 
            added_by_col="AddedBy",
            human_reward_col= "Majority",

            do_backup=False,
            backup_folder_name="backups",
            save_to_local=False,
            results_folder="output_results",
            max_retries=4,
            max_workers=32
        )

        print(f"All Rewards: {evaluator.all_raw_rewards}")


    except ValueError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()



