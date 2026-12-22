# The smallest Inkling job: enough to observe whether another computer already ran it.
import os; print("computed; left by an earlier job:", os.listdir(os.environ["OUT"]), os.listdir("..")); open(os.environ["OUT"] + "/model", "w").write(os.environ["MODEL"])
lock = os.environ["OUT"] + "/locked"                     # what can't be deleted by accident must still be gone for the next job
if not os.path.exists(lock): os.makedirs(lock + "/x"); os.chmod(lock, 0)
