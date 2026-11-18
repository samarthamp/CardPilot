"""A tiny two-user warehouse with the real schema, for the text-to-SQL and arm tests.

Importable as ``fixtures.sql_warehouse`` (pytest puts ``tests/`` on ``sys.path``).
"""

from __future__ import annotations

from pathlib import Path

import duckdb

DDL = """
CREATE TABLE users (user_id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, city VARCHAR NOT NULL,
  city_tier INTEGER NOT NULL, age INTEGER NOT NULL, persona VARCHAR NOT NULL,
  monthly_income_inr DECIMAL(12,2) NOT NULL, joined_on DATE NOT NULL);
CREATE TABLE cards (card_id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, issuer VARCHAR NOT NULL,
  segment VARCHAR NOT NULL);
CREATE TABLE user_cards (user_card_id VARCHAR PRIMARY KEY, user_id VARCHAR NOT NULL,
  card_id VARCHAR NOT NULL, last4 VARCHAR NOT NULL, opened_on DATE NOT NULL,
  credit_limit_inr DECIMAL(12,2) NOT NULL, billing_day INTEGER NOT NULL,
  payment_due_days INTEGER NOT NULL, payment_habit VARCHAR NOT NULL);
CREATE TABLE merchants (merchant_id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL,
  category VARCHAR NOT NULL, mcc VARCHAR NOT NULL, is_online BOOLEAN NOT NULL, city VARCHAR);
CREATE TABLE transactions (txn_id VARCHAR PRIMARY KEY, user_card_id VARCHAR NOT NULL,
  merchant_id VARCHAR NOT NULL, txn_at TIMESTAMP NOT NULL, descriptor VARCHAR NOT NULL,
  amount_inr DECIMAL(12,2) NOT NULL, original_currency VARCHAR NOT NULL,
  original_amount DECIMAL(12,2) NOT NULL, is_international BOOLEAN NOT NULL,
  channel VARCHAR NOT NULL, statement_id VARCHAR NOT NULL);
CREATE TABLE statements (statement_id VARCHAR PRIMARY KEY, user_card_id VARCHAR NOT NULL,
  period_start DATE NOT NULL, period_end DATE NOT NULL, statement_date DATE NOT NULL,
  due_date DATE NOT NULL, opening_balance_inr DECIMAL(12,2) NOT NULL,
  purchases_inr DECIMAL(12,2) NOT NULL, payments_inr DECIMAL(12,2) NOT NULL,
  credits_inr DECIMAL(12,2) NOT NULL, fees_inr DECIMAL(12,2) NOT NULL,
  interest_inr DECIMAL(12,2) NOT NULL, gst_inr DECIMAL(12,2) NOT NULL,
  total_due_inr DECIMAL(12,2) NOT NULL, minimum_due_inr DECIMAL(12,2) NOT NULL,
  reward_points INTEGER NOT NULL);
CREATE TABLE statement_lines (line_id VARCHAR PRIMARY KEY, statement_id VARCHAR NOT NULL,
  line_type VARCHAR NOT NULL, txn_id VARCHAR, posted_on DATE NOT NULL,
  description VARCHAR NOT NULL, amount_inr DECIMAL(12,2) NOT NULL, related_line_id VARCHAR);
CREATE TABLE payments (payment_id VARCHAR PRIMARY KEY, user_card_id VARCHAR NOT NULL,
  statement_id VARCHAR NOT NULL, paid_on DATE NOT NULL, amount_inr DECIMAL(12,2) NOT NULL,
  method VARCHAR NOT NULL);

INSERT INTO users VALUES
  ('u0001', 'Asha A', 'Pune', 2, 30, 'salaried', 100000, '2024-01-01'),
  ('u0002', 'Bala B', 'Delhi', 1, 40, 'family', 200000, '2023-01-01');
INSERT INTO cards VALUES
  ('hdfc-millennia', 'HDFC Bank Millennia Credit Card', 'hdfc', 'cashback'),
  ('axis-atlas', 'Axis Bank Atlas Credit Card', 'axis', 'premium-travel');
INSERT INTO user_cards VALUES
  ('uc00001', 'u0001', 'hdfc-millennia', '1111', '2024-01-01', 300000, 5, 20, 'full'),
  ('uc00002', 'u0002', 'axis-atlas', '2222', '2023-01-01', 600000, 10, 20, 'late');
INSERT INTO merchants VALUES
  ('m0001', 'Swiggy', 'food_delivery', '5812', true, NULL),
  ('m0002', 'Swiggy - Instamart', 'grocery', '5411', true, NULL);
INSERT INTO statements VALUES
  ('s000001', 'uc00001', '2026-01-06', '2026-02-05', '2026-02-05', '2026-02-25',
   0, 1000, 0, 0, 0, 0, 0, 1000, 200, 10),
  ('s000002', 'uc00002', '2026-01-11', '2026-02-10', '2026-02-10', '2026-03-02',
   0, 5000, 0, 0, 500, 0, 90, 5590, 1000, 50);
INSERT INTO transactions VALUES
  ('t0000001', 'uc00001', 'm0001', '2026-01-10 12:00:00', 'SWIGGY', 400, 'INR', 400, false,
   'online', 's000001'),
  ('t0000002', 'uc00001', 'm0002', '2026-01-20 12:00:00', 'INSTAMART', 600, 'INR', 600, false,
   'online', 's000001'),
  ('t0000003', 'uc00002', 'm0001', '2026-01-15 12:00:00', 'SWIGGY', 5000, 'INR', 5000, false,
   'online', 's000002');
INSERT INTO statement_lines VALUES
  ('l0000001', 's000001', 'purchase', 't0000001', '2026-01-10', 'SWIGGY', 400, NULL),
  ('l0000002', 's000001', 'purchase', 't0000002', '2026-01-20', 'INSTAMART', 600, NULL),
  ('l0000003', 's000002', 'purchase', 't0000003', '2026-01-15', 'SWIGGY', 5000, NULL),
  ('l0000004', 's000002', 'late_fee', NULL, '2026-02-10', 'LATE FEE', 500, NULL),
  ('l0000005', 's000002', 'gst', NULL, '2026-02-10', 'GST', 90, 'l0000004');
INSERT INTO payments VALUES
  ('p000001', 'uc00001', 's000001', '2026-02-20', 1000, 'upi'),
  ('p000002', 'uc00002', 's000002', '2026-03-09', 5590, 'netbanking');
"""


def build_warehouse(path: Path) -> Path:
    """Write the tiny warehouse to ``path`` (a .duckdb file) and return the path."""
    con = duckdb.connect(str(path))
    con.execute(DDL)
    con.close()
    return path
