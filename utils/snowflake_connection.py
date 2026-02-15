import snowflake.connector
import pandas as pd
import boto3
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import serialization
import logging


logger = logging.getLogger(__name__)


class SnowflakeConnection:
    def __init__(self, config: dict, secret_name: str, region_name: str):
        """
        Initialize Snowflake connection with basic config and AWS secret

        Args:
            config: Dictionary with Snowflake parameters (USERNAME, ACCOUNT, etc.)
            secret_name: AWS Secrets Manager secret name for private key
        """
        self.config = config
        self.secret_name = secret_name
        self.region_name = region_name
        self.conn = None
        self.cursor = None
        self.connect()

    def get_private_key(self):
        """Get private key from AWS Secrets Manager"""
        client = boto3.client("secretsmanager", region_name=self.region_name)
        response = client.get_secret_value(SecretId=self.secret_name)
        pem_key = response["SecretString"].encode()

        p_key = serialization.load_pem_private_key(
            pem_key, password=None, backend=default_backend()
        )

        return p_key.private_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )

    def connect(self):
        """Establish Snowflake connection"""
        private_key = self.get_private_key()

        self.conn = snowflake.connector.connect(
            user=self.config["USERNAME"],
            account=self.config["ACCOUNT"],
            warehouse=self.config["WAREHOUSE"],
            database=self.config["DATABASE"],
            schema=self.config["SCHEMA"],
            role=self.config["ROLE"],
            private_key=private_key,
        )

        self.cursor = self.conn.cursor()

    def execute_query(self, query: str) -> pd.DataFrame:
        """Execute SQL query and return results as DataFrame"""
        self.cursor.execute(query)
        columns = [col[0] for col in self.cursor.description]
        return pd.DataFrame(self.cursor.fetchall(), columns=columns)

    def get_snowflake_type(self, dtype):
        """Map pandas dtypes to Snowflake data types"""
        if pd.api.types.is_datetime64_any_dtype(dtype):
            return "TIMESTAMP"
        elif pd.api.types.is_float_dtype(dtype):
            return "FLOAT"
        elif pd.api.types.is_integer_dtype(dtype):
            return "INTEGER"
        elif pd.api.types.is_bool_dtype(dtype):
            return "BOOLEAN"
        else:
            return "VARCHAR"

    def write_to_snowflake(
        self, df: pd.DataFrame, table_name: str, schema: dict = None
    ):
        """
        Write DataFrame to Snowflake table

        Args:
            df: DataFrame to upload
            table_name: Fully qualified table name (e.g., 'sagemaker_production.v3_ptc."table_name"')
            schema: Optional dict of column_name: snowflake_type mappings
        """
        try:
            if df.empty:
                logger.warning(f"Empty DataFrame provided for table {table_name}")
                return

            # Use table_name directly since it's already properly formatted
            fully_qualified_name = table_name

            # Create columns definition
            columns = ", ".join(
                [
                    '"{}" {}'.format(
                        col,
                        (
                            schema[col]
                            if schema and col in schema
                            else self.get_snowflake_type(df[col].dtype)
                        ),
                    )
                    for col in df.columns
                ]
            )

            # Create table
            create_query = (
                f"CREATE TABLE IF NOT EXISTS {fully_qualified_name} ({columns})"
            )
            logger.info(
                f"Full CREATE TABLE query: {create_query}"
            )  # Added for debugging

            try:
                self.cursor.execute(create_query)
            except snowflake.connector.errors.ProgrammingError as e:
                logger.error(f"Error creating table: {str(e)}")
                logger.error(f"Query attempted: {create_query}")
                raise

            # Format data with proper NULL handling
            formatted_data = []
            for _, row in df.iterrows():
                formatted_row = []
                for val in row:
                    if pd.isna(val):
                        formatted_row.append(None)
                    elif isinstance(val, pd.Timestamp):
                        formatted_row.append(val.strftime("%Y-%m-%d %H:%M:%S"))
                    elif isinstance(val, bool):
                        formatted_row.append("TRUE" if val else "FALSE")
                    else:
                        formatted_row.append(str(val))
                formatted_data.append(formatted_row)

            # Insert data
            try:
                placeholders = ", ".join(["%s"] * len(df.columns))
                insert_query = (
                    f"INSERT INTO {fully_qualified_name} VALUES ({placeholders})"
                )
                logger.info(f"Executing insert query for {len(formatted_data)} rows")
                logger.debug(f"Insert query: {insert_query}")

                self.cursor.executemany(insert_query, formatted_data)
                self.conn.commit()
                logger.info(
                    f"Successfully inserted {len(formatted_data)} rows into {fully_qualified_name}"
                )

            except snowflake.connector.errors.ProgrammingError as e:
                logger.error(f"Error inserting data: {str(e)}")
                logger.error(f"Insert query: {insert_query}")
                logger.error(
                    f"First row of data: {formatted_data[0] if formatted_data else 'No data'}"
                )
                self.conn.rollback()
                raise

        except Exception as e:
            logger.error(f"Unexpected error in write_to_snowflake: {str(e)}")
            logger.error(f"Table name: {table_name}")
            logger.error(f"DataFrame columns: {df.columns.tolist()}")
            logger.error(f"DataFrame shape: {df.shape}")
            raise

    def close(self):
        """Close connections"""
        if self.cursor:
            self.cursor.close()
        if self.conn:
            self.conn.close()