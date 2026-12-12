from models import *
from decisions import *
import sys
det,enc=verification_models()
pd=combined_detector()
def measure(im):
    v=embedding(im,det,enc)
    p,a=pd.predict(face_crop(im,det))
    t=turn_offset(det.detect(im,landmarks=True)[2][0])
    return v,p,a,t
im=read_photo(sys.argv[1])
ref,p,a,t=measure(im)
print('Reference',p,a,t,flush=True)
for image in (im,ImageOps.mirror(im)):
    v,p,a,o=measure(image)
    s=torch.nn.functional.cosine_similarity(ref,v).item()
    print(s,p,a,o-t,verdict(s,p,a,saved=True),flush=True)
