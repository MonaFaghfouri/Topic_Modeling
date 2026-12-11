# Collection provenance and reproducibility boundary

The retained workbook has a posting-timestamp field and 25,508 rows. A separate pre-final count of 49,648 yields a net decrease of 24,140 rows (48.62%). These are corpus-stage counts. They do not identify record-level deletion reasons or demonstrate completeness of platform retrieval. The daily UTC tally is an audit of retained rows, including dates with zero retained rows.

The study records describe Twikit Latest and date-window filtering. An illustrative query is `lang:fa since:YYYY-MM-DD until:YYYY-MM-DD`. The current Twikit documentation describes the interface, not the historical invocation: https://twikit.readthedocs.io/en/latest/twikit.html

No historical invocation log, exact query list, actual download execution dates, original collector script or page-stop criterion could be found among the supplied inputs or public topic-modeling repository snapshot (GitHub head 9cbb4597a84c36c6251305f8798ab01f2a570ca5). Do not infer the actual retrieval interval from the posting timestamps. A date with zero retained rows could reflect collection, filtering or absence of retained matches. No new retrieval was performed.
