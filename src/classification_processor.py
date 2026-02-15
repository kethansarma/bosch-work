# from platform import processor
# import pandas as pd
# import time
# import json
# import re
# import logging
# from utils import SnowflakeConnection
# from datetime import datetime
# from config import DataConfig

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s %(levelname)s %(name)s %(message)s"
# )
# logger = logging.getLogger(__name__)
# class ClassificationProcessor:
#     def __init__(self, data_config):
#         """
#         Initialize the ClassificationProcessor with Snowflake connection details.
        
#         Args:
#             snowflake_connection: An existing Snowflake connection object (optional)
#             user: Snowflake username
#             password: Snowflake password
#             account: Snowflake account
#             warehouse: Snowflake warehouse
#             role: Snowflake role
#             database: Snowflake database
#             schema: Snowflake schema
#         """
#         self.data_config = data_config
#         self.snowflake = SnowflakeConnection(
#             self.data_config.snowflake.get_config(),
#             self.data_config.snowflake.secret_name,
#             self.data_config.snowflake.region_name,
#         )
    
#     def run_classification_query(self, temperature, start_account_num=None, end_account_num=None):
#         """
#         Run the classification query against Snowflake.
        
#         Args:
#             temperature: The temperature parameter for the LLM
#             start_account_num: Starting account number for batch processing
#             end_account_num: Ending account number for batch processing
            
#         Returns:
#             Tuple of (DataFrame with results, execution time in seconds)
#         """
#         classification_query = f'''
#         select
#         distinct account_id
#         ,account_name
#         ,subscription_account_id
#         ,account_num
#         ,snowflake.cortex.complete('claude-3-5-sonnet', 
#                 [
#                 {{
#                     'role': 'system',
#                     'content': 'You are an expert account name classifier for an observability dashboard. Your task is to analyze the provided JSON data and classify each account as "prod" or "non-prod".'
#                 }},
#                 {{
#                 'role': 'user',
#                 'content': '## INSTRUCTIONS\n\nAnalyze the JSON data provided below to classify each account. For each subscription, evaluate all its associated account IDs and flag them individually.\n\n### Classification Guidelines\n
#                 \n1.  **Account Name Analysis:** Primarily use the account name for classification. \n    * **Production Keywords:** `prod`, `prd`, `gateway`, `production`
#                 \n    * **Non-Production Keywords:** `stg`, `stag`, `preprod`, `pre-prod`, `test`, `demo`, `tst`, `non-prod`, `nonprod`, `non_production`, `poc`, `_poc`, `-poc`, `sandbox`, `non prod`, `non_prod`, `qa`, `dev`, `_dev`, `-dev`\n
#                 \n2.  **Data-Driven Decisions:** Use the metric data to support your classification. High usage and alert coverage typically suggest a production environment.If account name do not provide enough context to take decision, use metrics and percentage shares to take classification.Data for all accounts under a subscription is provided with usage shares, compare these values as well for classification.\n
#                 \n### Metric Definitions\n\n*All metrics are 6-month average values, except "Percentage share".*\n
#                 \n* **Average Pageview count:** Average pageview count of the account.\n* **Average ingest:** Average data ingest in GBs by the account.
#                 \n* **Average CCU:** Average compute consumption by the account.\n* **Avg CPU:** Average P95 CPU utilization by the account.
#                 \n* **Avg MEM:** Average memory utilization by the account.\n* **Average Alert coverage:** Average number of entities for which alerts have been configured.\n* **Percentage share:** The account\s share of a metric within its subscription. For Alert coverage, CPU utilization and Memory utilization the value is percentile ranging between 0-1. \n
#                 \n* ### Here is some validated data of accounts and their flags use this as training data to help the classification' ||(select training_data from EA_REPORTING.product_analytics.cxo_account_classification_training_data)||
#                 '\n### JSON Data for Analysis\n ' || json_data || '\n### REQUIRED OUTPUT FORMAT\n\n Return a json where For each account, mention account id provide the flag followed by a brief reason. Follow this format strictly.\n
#                 \n`"account id:" "value", Flag":"value", "Reason":Brief reason for classification.\n\n**Example:**\n`prod: Classified as production based on the "prd" suffix in the name and the highest resource consumption within the subscription.`'
#                 }}
#             ],
#             {{ 'temperature': {temperature} }}
#             ) as flag_and_reason
#     from
#         ea_reporting.product_analytics.fct_new_classification_accounts_monthly
#     where
#         1=1
#         and date_trunc('month',model_run_timestamp) = date_trunc('month',current_date)
#         and account_num >= {start_account_num} 
#         and account_num <= {end_account_num}

#         '''
        
#         start_time = time.time()
#         result_df = self.snowflake.execute_query(classification_query)
#         execution_time = time.time() - start_time
        
#         return result_df, execution_time

#     @staticmethod
#     def flatten_llm_classification_results(df):
#         """
#         Parse and flatten the LLM classification results.
        
#         Args:
#             df: DataFrame containing the raw LLM results
            
#         Returns:
#             DataFrame with extracted classification data
#         """
#         result_df = df.copy()
    
#         def extract_info(json_str):
#             try:
#                 # Parse the JSON
#                 data = json.loads(json_str)
                
#                 # Extract model information
#                 llm_model = data.get("model", "")
                
#                 # Extract usage data
#                 completion_tokens = data.get("usage", {}).get("completion_tokens", 0)
#                 prompt_tokens = data.get("usage", {}).get("prompt_tokens", 0)
#                 total_tokens = data.get("usage", {}).get("total_tokens", 0)
                
#                 # Extract the response message from choices array
#                 message_text = data.get("choices", [{}])[0].get("messages", "")
                
#                 # Primary pattern: "Flag":"value", "Reason": explanation text
#                 # This handles the specific format in the example with potential quotes escaping
#                 flag_reason_match = re.search(r'"Flag"\s*:\s*"([^"]+)"\s*,\s*"Reason"\s*:\s*([^"].*?)(?="\n|\Z)', message_text)
                
#                 flag = ""
#                 reason = ""
                
#                 if flag_reason_match:
#                     flag = flag_reason_match.group(1).strip()
#                     # Extract the reason, handling both quoted and unquoted formats
#                     reason_text = flag_reason_match.group(2).strip()
#                     # If reason starts with a quote, extract until the last quote before newline or end
#                     if reason_text.startswith('"'):
#                         reason_match = re.search(r'"(.*?)(?:"|$)', reason_text)
#                         if reason_match:
#                             reason = reason_match.group(1).strip()
#                     else:
#                         reason = reason_text
#                 else:
#                     # Backup patterns for different formats
                    
#                     # Try to find the specific format in the example
#                     backup_match = re.search(r'"Flag"\s*:\s*"([^"]+)"\s*,\s*"Reason"\s*:(.*?)(?:\n\n|\Z)', message_text)
#                     if backup_match:
#                         flag = backup_match.group(1).strip()
#                         reason = backup_match.group(2).strip()
#                     else:
#                         # Look for backtick format
#                         backtick_match = re.search(r'`([^:`]+):([^`]+)`', message_text)
#                         if backtick_match:
#                             flag = backtick_match.group(1).strip()
#                             reason = backtick_match.group(2).strip()
#                         else:
#                             # Look for any mention of flag/classification in the text
#                             alt_match = re.search(r'FLAG\s*:\s*([^\n]+)', message_text, re.IGNORECASE)
#                             if alt_match:
#                                 full_text = alt_match.group(1).strip()
#                                 # Try to separate flag from reason if there's a delimiter
#                                 parts = re.split(r'[-–—:;]', full_text, 1)
#                                 if len(parts) > 1:
#                                     flag = parts[0].strip()
#                                     reason = parts[1].strip()
#                                 else:
#                                     flag = full_text
                
#                 # Handle special case when reason contains quoted text
#                 if reason.startswith('"') and reason.endswith('"'):
#                     reason = reason[1:-1].strip()
                
#                 return {
#                     "flag": flag.lower(),
#                     "reason": reason,
#                     "llm_model": llm_model,
#                     "completion_tokens": completion_tokens,
#                     "prompt_tokens": prompt_tokens,
#                     "total_tokens": total_tokens
#                 }
#             except Exception as e:
#                 # Return empty values if parsing fails
#                 return {
#                     "flag": "",
#                     "reason": f"Error parsing JSON: {str(e)}",
#                     "llm_model": "",
#                     "completion_tokens": 0,
#                     "prompt_tokens": 0,
#                     "total_tokens": 0
#                 }
        
#         extracted_data = result_df["FLAG_AND_REASON"].apply(extract_info)
        
#         result_df["classification_flag"] = extracted_data.apply(lambda x: x.get("flag"))
#         result_df["classification_reason"] = extracted_data.apply(lambda x: x.get("reason"))
#         result_df["llm_model"] = extracted_data.apply(lambda x: x.get("llm_model"))
#         result_df["completion_tokens"] = extracted_data.apply(lambda x: x.get("completion_tokens"))
#         result_df["prompt_tokens"] = extracted_data.apply(lambda x: x.get("prompt_tokens"))
#         result_df["total_tokens"] = extracted_data.apply(lambda x: x.get("total_tokens"))

#         return result_df

#     def get_max_account_num(self):
#         """
#         Get the maximum account number from the database.
        
#         Returns:
#             Integer representing the maximum account number
#         """
#         account_num_query = '''
#         select
#             max(account_num) as max_account_count
#         from
#             ea_reporting.product_analytics.fct_new_classification_accounts_monthly
#         where
#             1=1
#             and date_trunc('month',model_run_timestamp) = date_trunc('month',current_date)
#         '''
#         result = self.snowflake.execute_query(account_num_query)
#         max_account_num = result['MAX_ACCOUNT_COUNT'].iloc[0] if result['MAX_ACCOUNT_COUNT'].iloc[0] is not None else 0
#         # max_account_num = 10
#         return max_account_num
    
#     def get_max_account_num_processed(self):
#         """
#         Get the maximum account number from the database.
        
#         Returns:
#             Integer representing the maximum account number
#         """
#         account_num_query = '''
#         select
#             max(ACCOUNT_NUM) as max_account_count
#         from
#             SAGEMAKER_PRODUCTION.CXO_DASHBOARD.ACCOUNT_CLASSIFICATION
#         where
#            1=1
#            and date_trunc('month',CREATED_AT) = date_trunc('month',current_date)
#         '''
        
#         result = self.snowflake.execute_query(account_num_query)
#         max_account_num = result['MAX_ACCOUNT_COUNT'].iloc[0] if result['MAX_ACCOUNT_COUNT'].iloc[0] is not None else 0
#         max_account_num = 0
#         return max_account_num

#     def process_classification(self, temperature=0, batch_size=10, max_accounts=None):
#         """
#         Process account classifications in batches.
        
#         Args:
#             temperature: The temperature parameter for the LLM
#             batch_size: Number of accounts to process in each batch
#             max_accounts: Maximum number of accounts to process (optional)
            
#         Returns:
#             DataFrame with classification results
#         """
#         all_dfs = []

#         max_account_num = self.get_max_account_num()
#         max_account_num_processed = self.get_max_account_num_processed()
#         accounts = max_account_num if max_accounts is None else min(max_accounts, max_account_num)
#         print("---",max_account_num, max_account_num_processed, accounts)
#         for i in range(max_account_num_processed + 1, accounts + 1, batch_size):
#             start_account = i
#             end_account = min(i + batch_size - 1, accounts)
#             print(f"Processing batch {(i-1)//batch_size + 1}: accounts {start_account} to {end_account}")

#             classification_df, exec_time = self.run_classification_query(
#                 temperature, 
#                 start_account_num=start_account,
#                 end_account_num=end_account
#             )

#             print(f"Query executed in {exec_time:.2f} seconds with temperature {temperature} for {len(classification_df)} accounts.")
            
#             flattened_df = self.flatten_llm_classification_results(classification_df)
#             final_df = flattened_df.copy()
#             final_df['created_at'] = datetime.now().strftime("%Y-%m-%d")
#             final_df.sort_values(by='ACCOUNT_NUM', ascending=True, inplace=True)
#             self.snowflake.write_to_snowflake(final_df, self.data_config.classification_account_table)
#             # all_dfs.append(flattened_df)
        
#         # if all_dfs:
#         #     final_df = pd.concat(all_dfs, ignore_index=True)
#         #     final_df.sort_values(by='ACCOUNT_NUM', ascending=True, inplace=True)
#         #     print(f"Classification complete. Processed {len(final_df)} accounts in total.")
#         #     return final_df
#         # else:
#         #     print("No accounts were processed.")
#         return "Processed Successfully"