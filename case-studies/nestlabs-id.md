# NestLabs ID: software for physiotherapy clinics

**Website:** [nestlabsid.com](https://nestlabsid.com) · **Portal:** [apps.nestlabsid.com](https://apps.nestlabsid.com) · **My role:** main developer of NestEMR, co-developer of NestClinic · **Code:** private

## Problem
A physiotherapy clinic has to run its schedule, therapy packages, cash and therapist pay, and also keep medical records that use standard diagnosis and functioning codes.

## Solution
**NestClinic**, clinic management:
- Therapist scheduling and therapy packages
- WhatsApp reminders when a package is nearly used up
- Daily cash book, therapist commission and payroll

**NestEMR**, electronic medical records:
- General and paediatric records
- AI-suggested ICD-10 and ICF codes, with the physiotherapist making the final decision
- Offline-capable web app and document export
- No separate login: therapists open it from NestClinic with single sign-on

## Architecture
| Part | Stack |
|---|---|
| NestEMR | Next.js, FastAPI, SQLAlchemy (async), PostgreSQL, Milvus, reranking |
| NestClinic | Express, Prisma, MySQL, Vue 3, Vuetify |
| Delivery | GitHub Actions, container images, automated deployment |

## Result
Used by physiotherapy clinics and partners in 11 Indonesian cities, as listed on the website.

## A design decision
The AI only suggests codes. A wrong diagnosis code in a medical record has real consequences, so the clinician stays in control.
