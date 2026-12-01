# Data dictionary: Inn on Wheels client world

Inn on Wheels is a **fictional** luxury car brand. Every row is simulated.
Tables in `main` are what a model or agent may use. Tables in `hidden` are the ground truth, used only to grade results.

## Observed tables (`main`)

### `clients`, one row per client
| Column | Type | Meaning |
|---|---|---|
| client_id | text | `C00001` … |
| region | text | North America, Europe, Middle East, Asia-Pacific, China |
| age | float | Age in years. **~8% missing** (at random) |
| wealth_tier | text | A = top 10%, B = next 30%, C = rest (coarse, as a CRM would store it) |
| tenure_years | float | Years as a client before 2022 |
| is_collector | bool | Owns several cars, buys more often |
| preferred_channel | text | app, phone, email, in_person. **Missing more often for low-engagement clients** |

### `vehicles`, one row per car owned
| Column | Type | Meaning |
|---|---|---|
| vehicle_id | text | `V000001` … |
| client_id | text | Owner |
| model | text | Aurora (flagship saloon), Meridian (saloon), Summit (SUV), Solstice (electric coupe), Zephyr (convertible) |
| purchase_date | date | |
| base_price | float | EUR, before bespoke |
| source | text | `pre_window` (owned before 2022) or `commission` (bought in the window) |

### `commissions`, one row per new car commissioned (2022-01 to 2026-06)
| Column | Type | Meaning |
|---|---|---|
| commission_id | text | `K000001` … |
| client_id | text | |
| model, base_price | | As above |
| date | date | |
| bespoke_value | float | EUR spent on bespoke personalisation. **The main outcome** |
| is_first_bespoke | bool | First bespoke commission with the brand |
| via_private_office | bool | Client visited a private office before commissioning. **The "treatment"** |

### `interactions`, one row per client, date and type
| Column | Type | Meaning |
|---|---|---|
| client_id, date | | `app_session` rows are monthly (dated the 1st) |
| type | text | app_session, event_invite, event_attended, service_visit, private_office_visit |
| count | int | Number of events (app sessions / service visits per month; otherwise 1) |

### `advisor_notes`, free-text CRM notes
| Column | Type | Meaning |
|---|---|---|
| note_id, client_id, date | | |
| text | text | 1–3 sentences. Contains typos and **fake personal details** (names, phone numbers) in ~15% of notes |

## Hidden tables (`hidden`), never use as model input
| Table | Columns | Meaning |
|---|---|---|
| ground_truth_clients | wealth_index, engagement, true_age, taste_* (6 themes, sum to 1), dominant_theme | The latent traits behind the observed data |
| ground_truth_commissions | visit_propensity, true_uplift, y0_no_visit, y1_visit | Both potential outcomes for every commission, and the true visit effect |
| ground_truth_notes | theme, phrase_id, pii_type, pii_value | Which taste theme and template phrase each note was written from, and the fake personal detail it contains (if any) |

## How the data is generated (short version)
- **Wealth** is log-normal: the top 10% of clients carry about 40% of bespoke value.
- **Purchases:** ~2.1% chance per client per month, higher for collectors and after attending an event.
- **Event invitations** favour rich, engaged clients (biased policy).
- **Private-office visits** are more likely for rich, engaged clients with good access: this is the confounding.
- **Bespoke value** = base price × bespoke share × region × wealth^0.6 × taste effect × (1 + true uplift if visited) × noise.
- **True uplift** = 2% + 18% × (art + heritage taste) + 7% if first bespoke − 6% if collector (never below 0).
- All numbers live in `config/default.yaml`.
