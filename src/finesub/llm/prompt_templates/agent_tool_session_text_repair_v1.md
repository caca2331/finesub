Your previous turn ended without a call to `submit`: an answer counts only as the `payload` of a `submit` call, never as chat text.$previous
FineSub took that chat text as your answer and checked it as a `submit` would. It did not pass, and the `repair_instruction` a `submit` of it would have returned is below. Do what it asks and call `submit` with that, then go on as your instructions say: on `accepted`, reply `submitted` and stop; on `repairable`, fix the answer and `submit` again.

<repair_instruction>
$repair_instruction
</repair_instruction>
