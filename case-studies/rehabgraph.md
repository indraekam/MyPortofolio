# RehabGraph: explainable clinical recommender

[Live demo](https://rehabgraph.vercel.app) · [Video walkthrough](https://youtu.be/Z2ahNeQyN-0) · [Code](https://github.com/indraekam/rehabgraph)

Built as a technical assignment. All patient cases are synthetic.

![RehabGraph recommender](https://raw.githubusercontent.com/indraekam/rehabgraph/HEAD/docs/screenshots/recommender.png)

## Problem
Physiotherapists reason along a chain: diagnosis (ICD-10), then functioning problems (WHO ICF), then interventions. A useful recommender must also explain why it suggests something.

## Approach
I modelled the chain as a graph of 2,055 nodes and 7,661 relationships.

## Why a graph database
- **Similar patients:** matching overlapping problem profiles takes two `MATCH` clauses instead of several self-joins.
- **Hierarchy:** "this function or anything below it" is a short relationship pattern instead of a recursive query.
- **Explanation:** the shortest path from diagnosis to intervention *is* the explanation, and the interface shows it.

## Solution
A Next.js (TypeScript) app that queries CognoDB over Bolt with the Neo4j driver: screening suggestions, case-history evidence, intervention recommendations and the evidence path behind them.

## Limits
Outcome figures come from synthetic data. They show how the system works, not clinical effectiveness.
