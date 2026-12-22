# The smallest Inkling job: enough to observe whether another computer already ran it.
import os; print("computed"); open(os.environ["OUT"] + "/model", "w").write(os.environ["MODEL"])
