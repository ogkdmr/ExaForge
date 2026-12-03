# Toy swarm task

Item: {id}
Word: {word}

1. Use your Bash tool to run exactly this command: printf '%s' '{word}' | rev
2. Then reply with only a JSON object, no prose and no code fence:
   {"id": "{id}", "word": "{word}", "reversed": "<the command's output>", "length": <number of characters in the word>}
