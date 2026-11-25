---
description: >
  Corrective suffix for the A9 decide step after a reply that named an action not offered or
  lacked its argument; appended to the rendered react_decide.v1 prompt. "previous" is the
  rejected reply as JSON, "error" says what was wrong.
variables: [error, previous]
---
Your previous reply:
{{ previous }}

was rejected: {{ error }}

Reply again with one of the actions offered above and its argument.
