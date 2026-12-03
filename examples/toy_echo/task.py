"""Custom check for the toy task: on top of the JSON Schema (done by
TemplateSwarmTask), the answer must actually be right."""

from exaforge.swarm.task import TemplateSwarmTask, Validation


class ToyEchoTask(TemplateSwarmTask):
    def validate_result(self, raw, item):
        checked = super().validate_result(raw, item)
        if not checked.ok:
            return checked
        answer, word = checked.result, item["word"]
        errors = []
        if answer["id"] != item["id"]:
            errors.append(f"id is {answer['id']!r}, expected {item['id']!r}")
        if answer["reversed"] != word[::-1]:
            errors.append(
                f"reversed is {answer['reversed']!r}, expected {word[::-1]!r}"
            )
        if answer["length"] != len(word):
            errors.append(f"length is {answer['length']}, expected {len(word)}")
        return Validation.invalid(*errors, result=answer) if errors else checked
