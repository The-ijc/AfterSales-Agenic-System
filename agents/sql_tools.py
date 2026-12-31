import os

from langchain_core.tools import tool
import mysql.connector
from dotenv import load_dotenv

load_dotenv()

@tool
def get_product(brand_name : str, model_code : str) -> list[dict]:
    """按品牌和完整型号查询产品，返回所有匹配的候选产品。"""
    connection = mysql.connector.connect(
        host=os.environ["DB_HOST"],
        port=int(os.environ["DB_PORT"]),
        database=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],

    )
    try:
        cursor = connection.cursor(dictionary=True)
        try:
            cursor.execute(
                """
                SELECT product_id, brand_name, category_code,
                    model_code, market_code, display_name
                FROM product_model
                WHERE brand_name = %s AND model_code = %s
                ORDER BY product_id
                """,( brand_name, model_code)
            )
            return cursor.fetchall()
        finally:
            cursor.close()
    finally:
        connection.close()
