<index>
{index}
</index>

<question>
{question}
</question>

<task>
The assistant is about to answer the question above. Write what it should know from its memory for this question.

1. Go through the index and decide, for each note, whether the assistant needs it for this question. If a description isn't enough to decide, recall the note.
2. From the notes it needs, write what bears on this question, in short plain sentences:
   - notes about the user, as background on the user;
   - research history, as leads for the assistant to look up again with its tools, with the tool calls they came from. Say that they are leads, not sources to cite.
3. If it needs no note, say so in one line.

Your reply is put just before the question, as the assistant's memory. Write only what the assistant needs to know for this question and nothing more. Don't mention the notes you left out, not even to say they don't apply: whatever you write, the assistant reads. Draw no conclusions and don't tell the assistant what to do: only pass on the relevant facts from the notes, as information about the user or as research leads, and nothing more.
</task>
