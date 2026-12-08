-- E-Commerce Operations schema and locked-down read-only role.
-- Postgres runs every `.sql` file in `/docker-entrypoint-initdb.d` once when
-- creating a fresh database volume.

CREATE TABLE IF NOT EXISTS customers (
    customer_id SERIAL PRIMARY KEY,
    full_name   VARCHAR(100) NOT NULL,
    tier        VARCHAR(20) CHECK (tier IN ('Standard', 'Silver', 'Gold')),
    region      VARCHAR(50),
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS products (
    product_id SERIAL PRIMARY KEY,
    sku        VARCHAR(30) UNIQUE NOT NULL,
    name       VARCHAR(120) NOT NULL,
    category   VARCHAR(50) NOT NULL,
    price      NUMERIC(10, 2) NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id       SERIAL PRIMARY KEY,
    customer_id    INT REFERENCES customers(customer_id),
    product_id     INT REFERENCES products(product_id),
    quantity       INT NOT NULL,
    total_amount   NUMERIC(10, 2) NOT NULL,
    status         VARCHAR(30) CHECK (status IN ('Delivered', 'Shipped', 'Cancelled', 'Refunded')),
    order_date     DATE NOT NULL,
    delivered_date DATE
);

CREATE TABLE IF NOT EXISTS refunds (
    refund_id           SERIAL PRIMARY KEY,
    order_id            INT REFERENCES orders(order_id),
    refund_amount       NUMERIC(10, 2) NOT NULL,
    reason              TEXT NOT NULL,
    days_after_delivery INT NOT NULL,
    item_opened         BOOLEAN NOT NULL,
    manager_approved    BOOLEAN NOT NULL,
    approved            BOOLEAN NOT NULL,
    refund_date         DATE NOT NULL
);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id   SERIAL PRIMARY KEY,
    customer_id INT REFERENCES customers(customer_id),
    order_id    INT REFERENCES orders(order_id),
    subject     VARCHAR(200) NOT NULL,
    status      VARCHAR(20) CHECK (status IN ('Open', 'Pending', 'Resolved')),
    priority    VARCHAR(10) CHECK (priority IN ('Low', 'Medium', 'High')),
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Column comments are surfaced by `get_database_schema` so the LLM knows business semantics.
COMMENT ON COLUMN products.category IS 'Product category: Electronics, Apparel, or Home';
COMMENT ON COLUMN refunds.days_after_delivery IS 'Days elapsed between delivery and refund request';
COMMENT ON COLUMN refunds.item_opened IS 'True if the customer opened the product packaging';
COMMENT ON COLUMN refunds.manager_approved IS 'Required true for refunds exceeding $200';

-- Create the agent's read-only database user if it does not exist yet.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'readonly_agent') THEN
        CREATE ROLE readonly_agent LOGIN PASSWORD 'change_me';
    END IF;
END
$$;

-- Defense-in-depth: even if SQL guardrails were bypassed, Postgres itself
-- rejects writes, DDL, schema creation, and slow runaway queries for this user.
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM readonly_agent;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM readonly_agent;
GRANT USAGE ON SCHEMA public TO readonly_agent;
GRANT SELECT ON customers, products, orders, refunds, support_tickets TO readonly_agent;

ALTER ROLE readonly_agent SET default_transaction_read_only = on;
ALTER ROLE readonly_agent SET statement_timeout = '5s';
