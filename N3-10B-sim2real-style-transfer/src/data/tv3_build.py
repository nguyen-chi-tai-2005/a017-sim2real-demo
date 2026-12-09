import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

CLASSES = ['pedestrian','rider','car','truck','bus','train','motorcycle','bicycle','traffic light','traffic sign']
CATS = [{'id':i+1,'name':n,'supercategory':'object'} for i,n in enumerate(CLASSES)]
MAP = {'Car':'car','Truck':'truck','Van':'truck'}
SCENES = {'Scene01':('train',[8,13,119,122,178,259,285,331]),'Scene02':('train',[8,29,117,119,122,132,178,218]),'Scene06':('train',[8,13,29,119,122,178,239,259]),'Scene18':('val',[8,119,122,178,239,259,285,331]),'Scene20':('test',[8,119,122,178,259,331,711,790])}
CID={c['name']:c['id'] for c in CATS}
def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        names=next(f).split()
        for l in f:
            if l.strip():
                v=l.split(); assert len(v)==len(names),(p,l); yield dict(zip(names,v))
def build(root,out):
    root,out=Path(root),Path(out)
    images=[]; anns=[]; audit=Counter(); records=[]; source_labels=Counter(); full_counts=Counter()
    for scene_idx,(scene,(split,frames)) in enumerate(SCENES.items(),1):
        base=root/scene/'clone'; info={int(r['trackID']):r['label'] for r in rows(base/'info.txt')}
        source_labels.update(info.values()); by=defaultdict(list); raw_frames=set()
        for r in rows(base/'bbox.txt'):
            if int(r['cameraID'])!=0: continue
            frame=int(r['frame']); raw_frames.add(frame)
            label=info.get(int(r['trackID']))
            if label in MAP and int(r['number_pixels'])>0: full_counts[MAP[label]]+=1
            if frame in frames: by[frame].append(r)
        for frame in frames:
            src=base/'frames'/'rgb'/'Camera_0'/f'rgb_{frame:05d}.jpg'
            assert src.is_file(),src
            with Image.open(src) as im: im.verify()
            with Image.open(src) as im: w,h=im.size
            iid=scene_idx*100000+frame; name=f'{scene}_clone_Camera_0_rgb_{frame:05d}.jpg'
            file_name='images/'+name
            image={'id':iid,'file_name':file_name,'width':w,'height':h,'scene':scene,'condition':'clone','camera':0,'frame':frame,'split':split}
            images.append(image)
            records.append({**image,'source_path':str(src.relative_to(root)),'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'gt_rows':len(by[frame])})
            seen=set()
            for r in by[frame]:
                track=int(r['trackID']); label=info.get(track); target=MAP.get(label)
                if not target: audit['unmapped_or_missing_track']+=1; continue
                if int(r['number_pixels'])<=0: audit['zero_visible_pixels']+=1; continue
                if track in seen: raise ValueError(f'duplicate track: {scene} {frame} {track}')
                # Source bounds are inclusive pixel coordinates; convert to COCO XYWH.
                x1=max(0,min(w,float(r['left']))); y1=max(0,min(h,float(r['top'])))
                x2=max(0,min(w,float(r['right'])+1)); y2=max(0,min(h,float(r['bottom'])+1))
                if x2<=x1 or y2<=y1: audit['degenerate_box']+=1; continue
                seen.add(track); bw,bh=x2-x1,y2-y1
                anns.append({'id':len(anns)+1,'image_id':iid,'category_id':CID[target],'bbox':[x1,y1,bw,bh],'area':bw*bh,'iscrowd':0,'track_id':track,'source_label':label,'visible_pixels':int(r['number_pixels']),'truncation_ratio':float(r['truncation_ratio']),'occupancy_ratio':float(r['occupancy_ratio'])})
    assert len(images) == 40 and len({i['id'] for i in images}) == 40
    out.mkdir(parents=True,exist_ok=True)
    def package(name,ims):
        folder=out/'data'/'processed'/name; ids={i['id'] for i in ims}; aa=[a for a in anns if a['image_id'] in ids]
        for i in ims:
            rec=next(r for r in records if r['id']==i['id']); dst=folder/i['file_name']; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(root/rec['source_path'],dst)
        fn='vkitti2_'+name+'_bdd10.json'; dump(folder/fn,{'info':{'description':'VKITTI2 detection bbox; BDD10 proposed taxonomy','version':'1.0','source':'VKITTI2 clone Camera_0'},'licenses':[],'images':ims,'annotations':aa,'categories':CATS})
        for a in aa:
            i=next(i for i in ims if i['id']==a['image_id']); x,y,w,h=a['bbox']; assert 0<=x and 0<=y and w>0 and h>0 and x+w<=i['width'] and y+h<=i['height']; assert a['category_id'] in CID.values()
        assert len({a['id'] for a in aa})==len(aa)
        assert all((folder/i['file_name']).is_file() for i in ims)
        return aa
    demo=package('demo40',images)
    integ=[i for i in images if i['split']=='train' and any(a['image_id']==i['id'] for a in anns)][:2]; assert len(integ)==2
    smoke=package('integration2',integ)
    splits=out/'data'/'splits'; groups={s:[i['id'] for i in images if i['split']==s] for s in ['train','val','test']}
    for s,ids in groups.items(): dump(splits/f'{s}.json',{'split':s,'image_ids':ids,'images':[r for r in records if r['split']==s]})
    dump(splits/'manifest.json',{'selection':'fixed frame IDs; clone Camera_0; 8 per scene; selected from available Drive files','scene_assignment':{k:v[0] for k,v in SCENES.items()},'integration_image_ids':[i['id'] for i in integ],'images':records})
    all_split_ids = [iid for ids in groups.values() for iid in ids]
    assert len(all_split_ids) == len(set(all_split_ids)) == 40
    report=out/'data'/'reports'; report.mkdir(parents=True,exist_ok=True)
    counts={s:Counter(a['category_id'] for a in demo if a['image_id'] in ids) for s,ids in groups.items()}; total=Counter(a['category_id'] for a in demo); small=Counter(a['category_id'] for a in smoke)
    with (report/'class_statistics.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f); wr.writerow(['category_id','class','train','val','test','demo40_total','integration2_total']); wr.writerows([[c['id'],c['name'],*[counts[s][c['id']] for s in groups],total[c['id']],small[c['id']]] for c in CATS])
    dump(report/'validation_report.json',{'images':len(images),'annotations':len(demo),'integration_images':len(integ),'integration_annotations':len(smoke),'split_sizes':{s:len(ids) for s,ids in groups.items()},'classes_present':[c['name'] for c in CATS if total[c['id']]],'source_track_counts':dict(source_labels),'filtered_rows':dict(audit),'images_without_mapped_annotations':[i['id'] for i in images if not any(a['image_id']==i['id'] for a in demo)],'full_clone_camera0_visible_raw_row_counts_before_box_validation':dict(full_counts),'checks':'unique IDs, valid references, positive in-bounds boxes, decodable images, nonoverlapping scene splits','mapping':MAP,'limitations':'Van mapped to truck provisionally; no traffic sign/light bbox in available info.txt; no masks; category IDs provisional; no BDD real images in this package.'})
    for i in integ:
        with Image.open(out/'data'/'processed'/'integration2'/i['file_name']) as im:
            im=im.convert('RGB'); d=ImageDraw.Draw(im)
            for a in smoke:
                if a['image_id']!=i['id']: continue
                x,y,w,h=a['bbox']; d.rectangle((x,y,x+w-1,y+h-1),outline='lime',width=2); d.text((x,y),CLASSES[a['category_id']-1],fill='yellow',stroke_width=1,stroke_fill='black')
            p=report/'previews'/Path(i['file_name']).name; p.parent.mkdir(exist_ok=True); im.save(p,quality=90)
    print(json.dumps(json.loads((report/'validation_report.json').read_text()),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args();build(a.root,a.out)
