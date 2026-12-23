-- Runs once, when the Postgres volume is empty.
-- After changing this file, run: docker compose down -v
-- All people below are fictional.

\set ON_ERROR_STOP on
\getenv ro_password HELPDESK_RO_PASSWORD
\getenv ticket_password HELPDESK_TICKET_PASSWORD

CREATE TABLE employees (
    employee_id TEXT PRIMARY KEY,
    full_name   TEXT NOT NULL,
    email       TEXT NOT NULL,
    phone       TEXT NOT NULL,
    department  TEXT NOT NULL,
    salary_inr  INTEGER NOT NULL
);

CREATE TABLE leave_balances (
    employee_id TEXT NOT NULL REFERENCES employees (employee_id),
    leave_type  TEXT NOT NULL CHECK (leave_type IN ('annual', 'sick')),
    total_days  NUMERIC(4, 1) NOT NULL,
    used_days   NUMERIC(4, 1) NOT NULL,
    PRIMARY KEY (employee_id, leave_type),
    CHECK (used_days >= 0 AND used_days <= total_days)
);

CREATE TABLE tickets (
    ticket_number INTEGER GENERATED ALWAYS AS IDENTITY (START WITH 1001) PRIMARY KEY,
    category      TEXT NOT NULL CHECK (category IN ('HR', 'IT')),
    priority      TEXT NOT NULL CHECK (priority IN ('low', 'medium', 'high')),
    summary       TEXT NOT NULL CHECK (length(summary) <= 500),
    status        TEXT NOT NULL DEFAULT 'open',
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

INSERT INTO employees VALUES
    ('E101', 'Aarav Mehta',     'aarav.mehta@meridianworks.example',     '+91 90000 00101', 'Engineering', 1850000),
    ('E102', 'Priya Nair',      'priya.nair@meridianworks.example',      '+91 90000 00102', 'Marketing',   1420000),
    ('E103', 'Rohan Gupta',     'rohan.gupta@meridianworks.example',     '+91 90000 00103', 'Sales',       1300000),
    ('E104', 'Sneha Kulkarni',  'sneha.kulkarni@meridianworks.example',  '+91 90000 00104', 'Engineering', 2100000),
    ('E105', 'Vikram Singh',    'vikram.singh@meridianworks.example',    '+91 90000 00105', 'Finance',     1650000),
    ('E106', 'Ananya Rao',      'ananya.rao@meridianworks.example',      '+91 90000 00106', 'HR',          1380000),
    ('E107', 'Karthik Iyer',    'karthik.iyer@meridianworks.example',    '+91 90000 00107', 'IT',          1540000),
    ('E108', 'Fatima Sheikh',   'fatima.sheikh@meridianworks.example',   '+91 90000 00108', 'Design',      1470000),
    ('E109', 'Daniel Fernandes','daniel.fernandes@meridianworks.example','+91 90000 00109', 'Operations',  1220000),
    ('E110', 'Meera Joshi',     'meera.joshi@meridianworks.example',     '+91 90000 00110', 'Marketing',   1350000);

INSERT INTO leave_balances VALUES
    ('E101', 'annual', 18, 5),  ('E101', 'sick', 10, 1),
    ('E102', 'annual', 18, 6),  ('E102', 'sick', 10, 2),
    ('E103', 'annual', 18, 18), ('E103', 'sick', 10, 4),
    ('E104', 'annual', 18, 9.5),('E104', 'sick', 10, 0),
    ('E105', 'annual', 18, 3),  ('E105', 'sick', 10, 3),
    ('E106', 'annual', 18, 11), ('E106', 'sick', 10, 1),
    ('E107', 'annual', 18, 7),  ('E107', 'sick', 10, 5),
    ('E108', 'annual', 18, 2),  ('E108', 'sick', 10, 0),
    ('E109', 'annual', 18, 14), ('E109', 'sick', 10, 6),
    ('E110', 'annual', 9, 1),   ('E110', 'sick', 5, 0);

-- The only thing the agent can read. No email, phone or salary.
CREATE VIEW employee_leave_view AS
SELECT e.employee_id,
       e.full_name,
       e.department,
       b.leave_type,
       b.total_days,
       b.used_days,
       b.total_days - b.used_days AS remaining_days
FROM employees e
JOIN leave_balances b USING (employee_id);

-- Role used by the MCP server: read one view, nothing else.
CREATE ROLE helpdesk_ro LOGIN PASSWORD :'ro_password';
ALTER ROLE helpdesk_ro SET default_transaction_read_only = on;
GRANT SELECT ON employee_leave_view TO helpdesk_ro;

-- Role used by create_ticket: add a ticket and read back its number.
CREATE ROLE helpdesk_ticket LOGIN PASSWORD :'ticket_password';
GRANT INSERT (category, priority, summary) ON tickets TO helpdesk_ticket;
GRANT SELECT (ticket_number) ON tickets TO helpdesk_ticket;
