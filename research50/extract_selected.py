"""Read concatenated ZIP parts directly from outer archive; never reconstruct on disk."""
import io,zipfile,bisect,csv,json,shutil,time
from pathlib import Path
from PIL import Image
ROOT=Path('/home/himesh/Documents/retinopathy/data/EyePACS_50pct')
RESERVE=20*1024**3
class Parts(io.RawIOBase):
 def __init__(self,z,names):
  self.z=z; self.names=names; self.offsets=[0]; self.pos=0; self.streams={}
  for n in names:self.offsets.append(self.offsets[-1]+z.getinfo(n).file_size)
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.pos
 def seek(self,p,whence=0):
  self.pos=p if whence==0 else self.pos+p if whence==1 else self.offsets[-1]+p
  if self.pos<0:raise ValueError('negative seek')
  return self.pos
 def read(self,n=-1):
  if n<0:n=self.offsets[-1]-self.pos
  pieces=[]
  while n>0 and self.pos<self.offsets[-1]:
   i=bisect.bisect_right(self.offsets,self.pos)-1
   if i not in self.streams:self.streams[i]=self.z.open(self.names[i])
   f=self.streams[i]; f.seek(self.pos-self.offsets[i]); amount=min(n,self.offsets[i+1]-self.pos)
   data=f.read(amount)
   if len(data)!=amount:raise IOError('Short archive read')
   pieces.append(data); self.pos+=amount; n-=amount
  return b''.join(pieces)
def main():
 rows=list(csv.DictReader((ROOT/'selected_images.csv').open()))
 wanted={r['image']+'.jpeg':r for r in rows}
 with zipfile.ZipFile('/home/himesh/Downloads/diabetic-retinopathy-detection.zip') as outer:
  names=[f'train.zip.{i:03}' for i in range(1,6)]
  with zipfile.ZipFile(Parts(outer,names)) as archive:
   entries=[i for i in archive.infolist() if Path(i.filename).name in wanted]
   if len(entries)!=len(wanted) or len({Path(i.filename).name for i in entries})!=len(wanted):raise ValueError('Missing or duplicate image archive entries')
   needed=sum(i.file_size for i in entries); free=shutil.disk_usage(ROOT).free
   plan={'selected_uncompressed_bytes':needed,'available_bytes':free,'required_reserve_bytes':RESERVE,'temporary_archive_bytes':0,'largest_image_bytes':max(i.file_size for i in entries)}
   (ROOT/'storage_plan.json').write_text(json.dumps(plan,indent=2)); print(json.dumps(plan),flush=True)
   if free-needed<RESERVE+2*1024**3:raise RuntimeError('Insufficient storage for selected images, 20 GiB reserve and 2 GiB run headroom')
   (ROOT/'images').mkdir(exist_ok=True)
   start=time.time()
   with (ROOT/'extraction_log.txt').open('a',buffering=1) as log:
    for num,i in enumerate(sorted(entries,key=lambda x:x.header_offset),1):
     target=ROOT/'images'/Path(i.filename).name
     if target.exists():
      if target.stat().st_size!=i.file_size:raise ValueError(f'Existing size mismatch: {target}')
      with Image.open(target) as im:im.load()
      continue
     if shutil.disk_usage(ROOT).free-i.file_size<RESERVE:raise RuntimeError('Disk reserve reached')
     tmp=target.with_suffix('.partial')
     if tmp.exists():raise RuntimeError(f'Partial file requires inspection: {tmp}')
     with archive.open(i) as source,tmp.open('xb') as dest:shutil.copyfileobj(source,dest,1024*1024)
     with Image.open(tmp) as im:im.load()
     tmp.rename(target)
     if num%250==0:log.write(f'{num}/{len(entries)} verified, elapsed {time.time()-start:.1f}s\n');print(f'{num}/{len(entries)}',flush=True)
    log.write('COMPLETE: all selected images decoded successfully; no JPEG recompression.\n')
   stats=json.loads((ROOT/'dataset_statistics.json').read_text());stats.update(status='extracted_and_decoded',verified_images=len(entries),image_bytes=needed,free_bytes_after_extraction=shutil.disk_usage(ROOT).free)
   (ROOT/'dataset_statistics.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
