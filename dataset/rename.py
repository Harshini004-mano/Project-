import os
os.chdir('cataract')
i=1
for file in os.listdir():
    src=file
    dst="cataract"+"_"+str(i)+".jpg"
    os.rename(src,dst)
    i+=1

