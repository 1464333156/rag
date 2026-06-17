"""将 OLIST Brazilian E-Commerce 数据集导入 MySQL。

用法：
  python setup_olist_mysql.py --password YOUR_MYSQL_PASSWORD
  python setup_olist_mysql.py --password YOUR_PASSWORD --user root --host localhost
  python setup_olist_mysql.py --password ... --dry-run   # 预览，不建库

数据来源: Kaggle olistbr/brazilian-ecommerce (CC0)
9 张 CSV 表，总量 ~128MB，约 100K 订单 / 99K 客户 / 33K 商品
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import pymysql
from tqdm import tqdm

# ── OLIST CSV 路径（kagglehub 缓存目录） ──
OLIST_DIR = os.path.join(
    os.path.expanduser("~"),
    ".cache", "kagglehub", "datasets", "olistbr", "brazilian-ecommerce", "versions", "2",
)

# ── 9 张表的 DDL ──
TABLES = {
    "customers": """
        CREATE TABLE IF NOT EXISTS customers (
            customer_id          VARCHAR(32)  PRIMARY KEY,
            customer_unique_id   VARCHAR(32)  NOT NULL,
            customer_zip_code_prefix INT,
            customer_city        VARCHAR(100),
            customer_state       VARCHAR(2),
            INDEX idx_customer_city (customer_city),
            INDEX idx_customer_state (customer_state)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    "geolocation": """
        CREATE TABLE IF NOT EXISTS geolocation (
            id                   BIGINT AUTO_INCREMENT PRIMARY KEY,
            geolocation_zip_code_prefix INT,
            geolocation_lat      DOUBLE,
            geolocation_lng      DOUBLE,
            geolocation_city     VARCHAR(100),
            geolocation_state    VARCHAR(2),
            INDEX idx_geo_zip (geolocation_zip_code_prefix),
            INDEX idx_geo_city (geolocation_city)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    "orders": """
        CREATE TABLE IF NOT EXISTS orders (
            order_id                     VARCHAR(32)  PRIMARY KEY,
            customer_id                  VARCHAR(32)  NOT NULL,
            order_status                 VARCHAR(20),
            order_purchase_timestamp     DATETIME,
            order_approved_at            DATETIME,
            order_delivered_carrier_date DATETIME,
            order_delivered_customer_date DATETIME,
            order_estimated_delivery_date DATETIME,
            INDEX idx_orders_customer (customer_id),
            INDEX idx_orders_status (order_status),
            INDEX idx_orders_purchase (order_purchase_timestamp)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    "order_items": """
        CREATE TABLE IF NOT EXISTS order_items (
            order_id             VARCHAR(32)  NOT NULL,
            order_item_id        INT          NOT NULL,
            product_id           VARCHAR(32),
            seller_id            VARCHAR(32),
            shipping_limit_date  DATETIME,
            price                DECIMAL(10,2),
            freight_value        DECIMAL(10,2),
            PRIMARY KEY (order_id, order_item_id),
            INDEX idx_items_product (product_id),
            INDEX idx_items_seller (seller_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    "order_payments": """
        CREATE TABLE IF NOT EXISTS order_payments (
            order_id             VARCHAR(32)  NOT NULL,
            payment_sequential   INT          NOT NULL,
            payment_type         VARCHAR(20),
            payment_installments INT,
            payment_value        DECIMAL(10,2),
            PRIMARY KEY (order_id, payment_sequential),
            INDEX idx_pay_type (payment_type)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    "order_reviews": """
        CREATE TABLE IF NOT EXISTS order_reviews (
            review_id            VARCHAR(32)  PRIMARY KEY,
            order_id             VARCHAR(32)  NOT NULL,
            review_score         TINYINT,
            review_comment_title TEXT,
            review_comment_message TEXT,
            review_creation_date DATETIME,
            review_answer_timestamp DATETIME,
            INDEX idx_reviews_order (order_id),
            INDEX idx_reviews_score (review_score),
            FULLTEXT idx_reviews_comment (review_comment_message)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    "products": """
        CREATE TABLE IF NOT EXISTS products (
            product_id                   VARCHAR(32)  PRIMARY KEY,
            product_category_name        VARCHAR(100),
            product_name_lenght          INT,
            product_description_lenght   INT,
            product_photos_qty           INT,
            product_weight_g             INT,
            product_length_cm            INT,
            product_height_cm            INT,
            product_width_cm             INT,
            INDEX idx_prod_cat (product_category_name)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    "sellers": """
        CREATE TABLE IF NOT EXISTS sellers (
            seller_id            VARCHAR(32)  PRIMARY KEY,
            seller_zip_code_prefix INT,
            seller_city          VARCHAR(100),
            seller_state         VARCHAR(2),
            INDEX idx_seller_city (seller_city)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    "category_translation": """
        CREATE TABLE IF NOT EXISTS category_translation (
            product_category_name          VARCHAR(100) PRIMARY KEY,
            product_category_name_english  VARCHAR(100)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
}

# CSV → 表名映射
CSV_TO_TABLE = {
    "olist_customers_dataset.csv":          "customers",
    "olist_geolocation_dataset.csv":        "geolocation",
    "olist_orders_dataset.csv":             "orders",
    "olist_order_items_dataset.csv":        "order_items",
    "olist_order_payments_dataset.csv":     "order_payments",
    "olist_order_reviews_dataset.csv":      "order_reviews",
    "olist_products_dataset.csv":           "products",
    "olist_sellers_dataset.csv":            "sellers",
    "product_category_name_translation.csv": "category_translation",
}


def create_database(conn, db_name: str = "olist"):
    """创建数据库（如果不存在）。"""
    with conn.cursor() as cur:
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                    f"DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
    conn.select_db(db_name)
    print(f"数据库 `{db_name}` 就绪")


def create_tables(conn):
    """创建所有表。"""
    with conn.cursor() as cur:
        for table_name, ddl in TABLES.items():
            cur.execute(ddl)
    conn.commit()
    print(f"共 {len(TABLES)} 张表就绪")


def import_csv(conn, csv_path: str, table_name: str, batch_size: int = 1000):
    """将单个 CSV 文件导入 MySQL 表。"""
    df = pd.read_csv(csv_path)

    # 将 NaN 替换为 None（MySQL NULL）
    # 先转为 object dtype，再逐值替换 NaN，确保 None 不会被 float64 吞掉
    import numpy as np
    df = df.astype(object)
    df = df.where(pd.notnull(df), None)

    # 将 numpy int64/float64 转为 Python 原生类型，pymysql 才能正确处理
    def _safe_tuple(row):
        vals = []
        for v in row:
            if v is None:
                vals.append(None)
            elif isinstance(v, (np.integer,)):
                vals.append(int(v))
            elif isinstance(v, (np.floating,)):
                vals.append(float(v))
            elif isinstance(v, np.bool_):
                vals.append(bool(v))
            else:
                vals.append(v)
        return tuple(vals)

    columns = list(df.columns)
    placeholders = ", ".join(["%s"] * len(columns))
    cols_quoted = ", ".join(f"`{c}`" for c in columns)
    sql = f"INSERT IGNORE INTO `{table_name}` ({cols_quoted}) VALUES ({placeholders})"

    total = len(df)
    inserted = 0

    with conn.cursor() as cur:
        for start in tqdm(range(0, total, batch_size), desc=f"  {table_name}", unit="batch"):
            batch = df.iloc[start:start + batch_size]
            rows = [_safe_tuple(row) for row in batch.values]
            cur.executemany(sql, rows)
            inserted += cur.rowcount
        conn.commit()

    return inserted, total


def main():
    parser = argparse.ArgumentParser(description="导入 OLIST 数据集到 MySQL")
    parser.add_argument("--user", default="root", help="MySQL 用户名（默认 root）")
    parser.add_argument("--password", required=True, help="MySQL 密码")
    parser.add_argument("--host", default="localhost", help="MySQL 地址（默认 localhost）")
    parser.add_argument("--port", type=int, default=3306, help="MySQL 端口（默认 3306）")
    parser.add_argument("--db", default="olist", help="数据库名（默认 olist）")
    parser.add_argument("--dry-run", action="store_true", help="预览模式，不写库")
    parser.add_argument("--data-dir", default=OLIST_DIR, help="CSV 文件目录")
    parser.add_argument("--batch", type=int, default=1000, help="批量插入大小（默认 1000）")
    parser.add_argument("--skip-geolocation", action="store_true",
                        help="跳过 geolocation 表（100 万行，最慢）")
    args = parser.parse_args()

    # 1. 检查 CSV 目录
    data_dir = args.data_dir
    if not os.path.isdir(data_dir):
        print(f"错误: CSV 目录不存在: {data_dir}")
        print("请先运行 kagglehub 下载数据集或指定 --data-dir")
        sys.exit(1)

    csv_files = {f: t for f, t in CSV_TO_TABLE.items()
                 if os.path.exists(os.path.join(data_dir, f))}

    if args.skip_geolocation:
        csv_files.pop("olist_geolocation_dataset.csv", None)
        print("已跳过 geolocation 表")

    if not csv_files:
        print("错误: 未找到任何 CSV 文件")
        sys.exit(1)

    print(f"数据目录: {data_dir}")
    print(f"待导入: {len(csv_files)} 张表")
    print()

    # 2. 预览模式
    if args.dry_run:
        for csv_file, table_name in csv_files.items():
            csv_path = os.path.join(data_dir, csv_file)
            df = pd.read_csv(csv_path)
            print(f"  {table_name:<25} {len(df):>10,} 行  |  {csv_file}")
        print(f"\n[Dry-run] 预览完成，未写入 MySQL。")
        return

    # 3. 连接 MySQL
    print(f"连接 MySQL: {args.user}@{args.host}:{args.port} ...")
    try:
        conn = pymysql.connect(
            host=args.host,
            port=args.port,
            user=args.user,
            password=args.password,
            charset="utf8mb4",
            local_infile=True,
        )
    except pymysql.MySQLError as e:
        print(f"连接失败: {e}")
        sys.exit(1)

    try:
        t_start = time.perf_counter()

        create_database(conn, args.db)
        create_tables(conn)

        print()
        total_inserted = 0
        total_rows = 0

        for csv_file, table_name in csv_files.items():
            csv_path = os.path.join(data_dir, csv_file)
            print(f"导入 {csv_file} → {table_name} ...")
            inserted, rows = import_csv(conn, csv_path, table_name, batch_size=args.batch)
            total_inserted += inserted
            total_rows += rows
            print(f"  → {inserted:,} / {rows:,} 行\n")

        elapsed = time.perf_counter() - t_start
        print(f"导入完成!")
        print(f"  总计: {total_inserted:,} / {total_rows:,} 行")
        print(f"  耗时: {elapsed:.1f} 秒")
        print(f"  数据库: {args.db}")

        # 展示表概览
        with conn.cursor() as cur:
            cur.execute("SHOW TABLES")
            tables = [r[0] for r in cur.fetchall()]
            print(f"\n  当前 {args.db} 中共 {len(tables)} 张表:")
            for t in tables:
                cur.execute(f"SELECT COUNT(*) FROM `{t}`")
                count = cur.fetchone()[0]
                print(f"    {t:<25} {count:>10,} 行")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
