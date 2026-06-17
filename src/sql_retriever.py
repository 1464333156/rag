"""Text-to-SQL retriever for OLIST Brazilian E-Commerce MySQL database.

Translates natural language questions about orders/customers/products into SQL,
executes the query, and returns a natural language answer.
"""

from __future__ import annotations

import time
from typing import List, Tuple, Any, Dict

import pymysql
from dbutils.pooled_db import PooledDB
from langchain_openai import ChatOpenAI
from loguru import logger

from src import config

# ── OLIST Schema (compact DDL for LLM prompt) ──

OLIST_SCHEMA = """
OLIST Brazilian E-Commerce Database (MySQL):

TABLE customers (
    customer_id VARCHAR(32) PRIMARY KEY,         -- unique customer
    customer_unique_id VARCHAR(32),
    customer_zip_code_prefix INT,
    customer_city VARCHAR(100),
    customer_state VARCHAR(2)                    -- e.g. 'SP', 'RJ'
)

TABLE orders (
    order_id VARCHAR(32) PRIMARY KEY,
    customer_id VARCHAR(32) → customers,          -- FK
    order_status VARCHAR(20),                    -- 'delivered','shipped','canceled','processing','approved',...
    order_purchase_timestamp DATETIME,
    order_approved_at DATETIME,
    order_delivered_carrier_date DATETIME,
    order_delivered_customer_date DATETIME,
    order_estimated_delivery_date DATETIME
)

TABLE order_items (
    order_id VARCHAR(32) → orders,               -- FK (composite PK)
    order_item_id INT,                            -- line number (composite PK)
    product_id VARCHAR(32) → products,            -- FK
    seller_id VARCHAR(32) → sellers,              -- FK
    shipping_limit_date DATETIME,
    price DECIMAL(10,2),
    freight_value DECIMAL(10,2)
)

TABLE order_payments (
    order_id VARCHAR(32) → orders,               -- FK (composite PK)
    payment_sequential INT,                       -- installment number (composite PK)
    payment_type VARCHAR(20),                    -- 'credit_card','boleto','voucher','debit_card'
    payment_installments INT,
    payment_value DECIMAL(10,2)
)

TABLE order_reviews (
    review_id VARCHAR(32) PRIMARY KEY,
    order_id VARCHAR(32) → orders,               -- FK
    review_score TINYINT,                        -- 1-5
    review_comment_title TEXT,
    review_comment_message TEXT,
    review_creation_date DATETIME,
    review_answer_timestamp DATETIME
)

TABLE products (
    product_id VARCHAR(32) PRIMARY KEY,
    product_category_name VARCHAR(100),          -- Portuguese, use category_translation for English
    product_name_lenght INT,
    product_description_lenght INT,
    product_photos_qty INT,
    product_weight_g INT,
    product_length_cm INT,
    product_height_cm INT,
    product_width_cm INT
)

TABLE sellers (
    seller_id VARCHAR(32) PRIMARY KEY,
    seller_zip_code_prefix INT,
    seller_city VARCHAR(100),
    seller_state VARCHAR(2)
)

TABLE category_translation (
    product_category_name VARCHAR(100) PRIMARY KEY,  -- Portuguese original
    product_category_name_english VARCHAR(100)        -- English translation
)

Key JOIN paths:
  orders → customers (customer_id)
  orders → order_items (order_id)
  orders → order_payments (order_id)
  orders → order_reviews (order_id)
  order_items → products (product_id)
  order_items → sellers (seller_id)
  products → category_translation (product_category_name)

Notes:
- order_status values: 'delivered', 'shipped', 'canceled', 'processing', 'approved', 'invoiced', 'created', 'unavailable'
- payment_type values: 'credit_card', 'boleto', 'voucher', 'debit_card'
- Dates are in Brazilian time (UTC-3)
- product categories are in Portuguese; join category_translation for English names
"""

SQL_FEW_SHOT = """
Example 1:
Q: "How many orders are there in total?"
SQL: SELECT COUNT(*) AS total_orders FROM orders;

Example 2:
Q: "What are the top 5 product categories by total sales value?"
SQL:
SELECT ct.product_category_name_english AS category,
       ROUND(SUM(oi.price), 2) AS total_revenue
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id
JOIN category_translation ct ON p.product_category_name = ct.product_category_name
GROUP BY ct.product_category_name_english
ORDER BY total_revenue DESC
LIMIT 5;

Example 3:
Q: "How many customers are there in São Paulo (SP)?"
SQL: SELECT COUNT(*) AS customer_count FROM customers WHERE customer_state = 'SP';

Example 4:
Q: "What is the average review score?"
SQL: SELECT ROUND(AVG(review_score), 2) AS avg_score FROM order_reviews;

Example 5:
Q: "Show me the monthly order count for 2017"
SQL:
SELECT DATE_FORMAT(order_purchase_timestamp, '%Y-%m') AS month,
       COUNT(*) AS order_count
FROM orders
WHERE YEAR(order_purchase_timestamp) = 2017
GROUP BY month
ORDER BY month;

Example 6:
Q: "Which sellers have the most orders?"
SQL:
SELECT s.seller_id, s.seller_city, s.seller_state, COUNT(DISTINCT oi.order_id) AS order_count
FROM order_items oi
JOIN sellers s ON oi.seller_id = s.seller_id
GROUP BY s.seller_id, s.seller_city, s.seller_state
ORDER BY order_count DESC
LIMIT 10;
"""

MAX_RESULT_ROWS = 50


class SqlRetriever:
    """NL → SQL → Execute → Format pipeline for OLIST MySQL."""

    def __init__(self):
        self._llm = ChatOpenAI(
            model=config.chat_model_name,
            api_key=config.deepseek_api_key,
            base_url=config.deepseek_base_url,
            temperature=0,  # deterministic SQL generation
        )
        self._pool = PooledDB(
            creator=pymysql,
            mincached=1,
            maxcached=5,
            maxconnections=10,
            blocking=True,
            host=config.mysql_host,
            port=config.mysql_port,
            user=config.mysql_user,
            password=config.mysql_password,
            database=config.mysql_db,
            charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
        )

    # ── public API ──

    def retrieve(self, question: str) -> Dict[str, Any]:
        """Execute full pipeline and return structured result.

        Returns dict with keys: answer, sql, columns, data, error (if any).
        """
        t0 = time.perf_counter()

        # 1. Generate SQL
        t1 = time.perf_counter()
        sql = self._generate_sql(question)
        sql_generate_ms = (time.perf_counter() - t1) * 1000
        if not sql:
            return {"error": "SQL generation failed", "answer": "", "sql": "", "columns": [], "data": []}

        # 2. Execute
        t2 = time.perf_counter()
        columns, rows = self._execute_sql(sql)
        sql_execute_ms = (time.perf_counter() - t2) * 1000

        # 3. Format answer
        t3 = time.perf_counter()
        answer = self._format_answer(question, sql, columns, rows)
        format_ms = (time.perf_counter() - t3) * 1000

        logger.bind(stage="sql_retrieve").debug(
            f"q={question[:60]}  rows={len(rows)}  "
            f"sql_gen={sql_generate_ms:.0f}ms  sql_exec={sql_execute_ms:.0f}ms  "
            f"fmt={format_ms:.0f}ms  total={time.perf_counter() - t0:.3f}s"
        )

        return {
            "answer": answer,
            "sql": sql,
            "columns": columns,
            "data": rows,
        }

    # ── stages ──

    def _generate_sql(self, question: str) -> str:
        prompt = f"""You are a MySQL expert. Given the following database schema, write a SELECT-only SQL query to answer the user's question.

{OLIST_SCHEMA}

Here are some examples:
{SQL_FEW_SHOT}

Rules:
- ONLY output the SQL query, nothing else (no markdown, no explanation).
- Use ONLY SELECT statements. No INSERT/UPDATE/DELETE/DDL.
- Always LIMIT to at most {MAX_RESULT_ROWS} rows.
- Use table aliases for readability (e.g., o for orders, c for customers).
- For aggregation queries, include a reasonable GROUP BY.
- If the question is ambiguous, choose the most reasonable interpretation.

User question: {question}

SQL:"""

        try:
            response = self._llm.invoke(prompt)
            sql = response.content.strip()
            # Strip markdown code fences if present
            for prefix in ("```sql", "```"):
                if sql.startswith(prefix):
                    sql = sql[len(prefix):]
            if sql.endswith("```"):
                sql = sql[:-3]
            sql = sql.strip()
            logger.bind(stage="sql_generate").debug(f"q={question[:60]}  sql={sql[:120]}")
            return sql
        except Exception as e:
            logger.warning(f"SQL generation failed: {e}")
            return ""

    def _execute_sql(self, sql: str) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Execute SQL and return (column_names, rows)."""
        try:
            with self._pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql)
                    rows = cur.fetchall()
                    columns = [d[0] for d in cur.description] if cur.description else []
                    logger.bind(stage="sql_execute").debug(f"rows={len(rows)}  cols={columns}")
                    return columns, rows[:MAX_RESULT_ROWS]
        except pymysql.MySQLError as e:
            logger.warning(f"SQL execution error: {e}")
            return [], []

    def _format_answer(
        self,
        question: str,
        sql: str,
        columns: List[str],
        rows: List[Dict[str, Any]],
    ) -> str:
        """Use LLM to translate SQL results into natural language answer."""
        if not columns:
            return "查询结果为空，请确认查询条件是否正确。"

        row_count = len(rows)

        # Format data as compact markdown table
        header = " | ".join(columns)
        sep = "-" * len(header)
        lines = []
        for row in rows:
            values = [str(row.get(c, "")) for c in columns]
            lines.append(" | ".join(values))

        table_str = "\n".join([header, sep] + lines)

        prompt = f"""你是电商平台智能客服助手。根据以下数据库查询结果，用客服口吻回答客户的问题。

客户问题: {question}

查询语句: {sql}

查询结果（{row_count} 行）:
{table_str}

要求:
- 用中文回答。
- 友好、专业、简洁，像个真正的客服人员。
- 自然地带出关键数据，不要用表格或数据报告格式。
- 如果结果为空，委婉告知并建议进一步帮助。
- 金额格式化为人民币（如 ¥123.45）。
- 绝对不要提 SQL、数据库、查询等字眼。

回答:"""

        try:
            response = self._llm.invoke(prompt)
            return response.content.strip()
        except Exception as e:
            logger.warning(f"Answer formatting failed: {e}")
            # Fallback: return raw data summary
            if row_count == 1:
                return f"查询结果: {rows[0]}"
            return f"共查到 {row_count} 条记录。"


if __name__ == "__main__":
    sr = SqlRetriever()
    result = sr.retrieve("How many orders are there in total?")
    print("Answer:", result["answer"])
    print("SQL:", result["sql"])
    print("Rows:", len(result["data"]))
