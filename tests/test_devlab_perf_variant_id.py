"""devlab_perf.sh variant preparation: a variant of another card ("card": ORG/REPO) serves under the job's model id.

Every step requests the job card's model id. A variant fetched from another repo kept its own id, so loom-serve answered
404 (model not found) on every step of that variant: the live card could not be measured beside a staged one in one job."""
import json, os, re, subprocess, sys, tempfile, unittest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", ".github", "scripts", "devlab_perf.sh")


def _prep_program():
    text = open(SCRIPT).read()
    m = re.search(r'"\$RDEV" "\$RSUF" "\$cardid" <<\'EOF\' \|\| exit 1\n(.*?)\nEOF\n', text, re.S)
    assert m, "the variant preparation heredoc (its argv 10 is the job's model id)"
    return m.group(1)


class VariantModelId(unittest.TestCase):
    def _run(self, own_id, job_id):
        with tempfile.TemporaryDirectory() as w:
            p = os.path.join(w, "model.json")
            json.dump({"model": {"id": own_id}, "presets": {"chat": {"execution": {"context_capacity": 262144}}}}, open(p, "w"))
            subprocess.run([sys.executable, "-c", _prep_program(), p, "{}", f"{job_id}-live", "null", "null", "null", "", "", "-", job_id],
                           check=True, capture_output=True, text=True)
            return json.load(open(p))["model"]["id"], json.load(open(os.path.join(w, "model_ab.json")))["model"]["id"]

    def test_variant_of_another_card_takes_the_job_id(self):
        self.assertEqual(self._run("unsloth/Other-Model", "unsloth/Job-Model"), ("unsloth/Job-Model", "unsloth/Job-Model-live"))

    def test_same_card_unchanged(self):
        self.assertEqual(self._run("unsloth/Job-Model", "unsloth/Job-Model"), ("unsloth/Job-Model", "unsloth/Job-Model-live"))


if __name__ == "__main__":
    unittest.main()
