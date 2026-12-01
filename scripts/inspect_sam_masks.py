"""Inspect SAM2 proposals without berry filtering; never changes detector settings."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

ROOT=Path('/home/fyandun/projects/ctgc')
OUT=ROOT/'outputs/berries/sam_raw_review_frame311'

def draw(image,masks):
    out=image.copy()
    rng=np.random.default_rng(17)
    for m in sorted(masks,key=lambda m:-int(m['segmentation'].sum())):
        seg=m['segmentation']
        colour=tuple(int(v) for v in rng.integers(50,240,3))
        out[seg]=(.6*out[seg]+.4*np.array(colour)).astype(np.uint8)
        cs,_=cv2.findContours(seg.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out,cs,-1,colour,1)
    return out

def main():
    OUT.mkdir(exist_ok=True)
    image=cv2.imread(str(ROOT/'data/elena_IMG4679/undistorted/images/frame00311.jpg'))
    rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    model=build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml','/home/fyandun/sam2.1_hiera_large.pt',device='cuda',apply_postprocessing=False)
    results=[]
    for tag,iou,stability in [('standard',.88,.90),('relaxed_quality',.70,.80)]:
        gen=SAM2AutomaticMaskGenerator(model,points_per_side=48,points_per_batch=8,pred_iou_thresh=iou,stability_score_thresh=stability,crop_n_layers=0,min_mask_region_area=30)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            masks=gen.generate(rgb)
        np.savez_compressed(OUT/f'{tag}.npz',packed=np.packbits(np.stack([m['segmentation'] for m in masks]),axis=-1),shape=rgb.shape[:2],iou=[m['predicted_iou'] for m in masks],stability=[m['stability_score'] for m in masks])
        over=draw(image,masks)
        cv2.imwrite(str(OUT/f'{tag}_full.jpg'),over)
        cv2.imwrite(str(OUT/f'{tag}_bunch.jpg'),cv2.resize(over[147:449,96:393],(891,906)))
        results.append({'variant':tag,'raw_sam_masks':len(masks),'pred_iou_thresh':iou,'stability_score_thresh':stability})
        print(results[-1],flush=True)
    crop=cv2.resize(image[147:449,96:393],(891,906))
    for x in range(100,394,20):
        cv2.line(crop,((x-96)*3,0),((x-96)*3,905),(160,160,160),1)
        cv2.putText(crop,str(x),((x-96)*3+2,18),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
    for y in range(160,450,20):
        cv2.line(crop,(0,(y-147)*3),(890,(y-147)*3),(160,160,160),1)
        cv2.putText(crop,str(y),(2,(y-147)*3-2),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
    cv2.imwrite(str(OUT/'coordinates.jpg'),crop)
    (OUT/'summary.json').write_text(json.dumps({'image':'frame00311.jpg','note':'Full original image, no berry colour/area/shape/overlap filtering. SAM quality thresholds and NMS remain. Relaxed run changes only SAM quality thresholds. Native full-image context differs from original tiling.','runs':results},indent=2)+'\n')

if __name__=='__main__': main()

# Targeted audit is kept in this diagnostic file to avoid changing production code.
def audit_targets():
    from scipy import ndimage
    from berry_reconstruction.berry_masks import berry_colour_mask,shape_stats
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    image=cv2.imread(str(ROOT/'data/elena_IMG4679/undistorted/images/frame00311.jpg'))
    up=cv2.cvtColor(cv2.resize(image,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB)
    points=[('A',258,269,12),('B',280,259,13),('C',294,235,11),('D',299,265,10),('E',238,309,10)]
    choices={name:[] for name,*_ in points}
    H,W=up.shape[:2]; xs=list(range(0,W-1024+1,716)); ys=list(range(0,H-1024+1,716))
    if xs[-1]+1024<W: xs.append(W-1024)
    if ys[-1]+1024<H: ys.append(H-1024)
    cache_dir=ROOT/'outputs/berries/context_comparison_20261106'
    raw_roi=[]
    for tile_id,(oy,ox) in enumerate((y,x) for y in ys for x in xs):
        tile=up[oy:oy+1024,ox:ox+1024]
        z=np.load(cache_dir/f'frame00311_tiled_{tile_id:02d}.npz')
        masks=np.unpackbits(z['packed'],axis=-1)[...,:tile.shape[1]].astype(bool)
        colour=berry_colour_mask(tile)
        sat25=berry_colour_mask(tile,sat_min=25)
        statuses={}; candidates=[]
        for index,seg in enumerate(masks):
            area=int(seg.sum())
            ratio=float(colour[seg].mean())
            st={'tile':tile_id,'mask':index,'area_native':area/16,'colour_fraction':ratio,'sat25_fraction':float(sat25[seg].mean())}
            if area<250 or area>1500*16: st['reason']='area'
            elif ratio<.5: st['reason']='colour'
            else: candidates.append((index,seg))
            statuses[index]=st
        claimed=np.zeros(tile.shape[:2],bool)
        for index,seg in sorted(candidates,key=lambda v:v[1].sum()):
            st=statuses[index]; free=seg & ~claimed
            st['free_fraction']=float(free.sum()/seg.sum())
            if free.sum()<.7*seg.sum(): st['reason']='overlap'; continue
            free=ndimage.binary_closing(free,structure=np.ones((3,3)))
            lab,n=ndimage.label(free)
            if not n: st['reason']='empty';continue
            sizes=ndimage.sum(free,lab,range(1,n+1));piece=lab==int(np.argmax(sizes))+1
            if piece.sum()<250: st['reason']='piece_area';continue
            shape=shape_stats(piece)
            st['piece_circularity'],st['piece_solidity']=shape if shape else (None,None)
            if shape is None or shape[0]<.7 or shape[1]<.88: st['reason']='shape';continue
            claimed|=piece
            yy,xx=np.nonzero(piece)
            st['reason']='tile_border' if xx.min()<=2 or yy.min()<=2 or xx.max()>=1021 or yy.max()>=1021 else 'accepted_before_dedup'
        for index,seg in enumerate(masks):
            st=statuses[index]
            if st['area_native']<15 or st['area_native']>2000: continue
            yy,xx=np.nonzero(seg);cx=xx.mean()/4+ox/4;cy=yy.mean()/4+oy/4
            for name,x,y,r in points:
                px,py=round(x*4-ox),round(y*4-oy)
                if not(0<=px<seg.shape[1] and 0<=py<seg.shape[0]) or not seg[py,px]:continue
                dist=np.hypot(cx-x,cy-y)
                if dist>r*1.5:continue
                shape=shape_stats(seg)
                details=dict(st,raw_circularity=shape[0] if shape else None,raw_solidity=shape[1] if shape else None,cx=cx,cy=cy)
                rank=dist/r+.5*abs(np.log(st['area_native']/(np.pi*r*r)))
                canvas=np.zeros(image.shape[:2],np.uint8)
                canvas[np.clip(np.rint(yy/4+oy/4).astype(int),0,image.shape[0]-1),np.clip(np.rint(xx/4+ox/4).astype(int),0,image.shape[1]-1)]=1
                choices[name].append((rank,details,canvas))
            # Preserve every raw proposal intersecting the target ROI, without berry filters.
            if 96<=cx<393 and 147<=cy<449:
                canvas=np.zeros(image.shape[:2],bool)
                canvas[np.clip(np.rint(yy/4+oy/4).astype(int),0,image.shape[0]-1),np.clip(np.rint(xx/4+ox/4).astype(int),0,image.shape[1]-1)]=True
                raw_roi.append({'segmentation':canvas})
    results=[]; panels=[]
    for name,x,y,r in points:
        candidates=sorted(choices[name],key=lambda v:v[0])
        patch=image[max(0,y-40):y+40,max(0,x-40):x+40].copy()
        if candidates:
            _,details,mask=candidates[0]
            cs,_=cv2.findContours(mask[y-40:y+40,x-40:x+40],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(patch,cs,-1,(0,255,255),1)
            label=f'{name}: {details["reason"]}'
        else: details=None;label=f'{name}: no local proposal'
        patch=cv2.resize(patch,(280,280))
        head=np.full((65,280,3),245,np.uint8)
        cv2.putText(head,label,(5,23),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
        if details:
            cv2.putText(head,f'colour {details["colour_fraction"]:.2f}, circ {details["raw_circularity"]:.2f}',(5,47),cv2.FONT_HERSHEY_SIMPLEX,.43,(0,0,0),1)
        panels.append(np.concatenate([head,patch]))
        results.append({'target':name,'point_xy':[x,y],'best_local_proposal':details,'other_local_proposals':[c[1] for c in candidates[:8]]})
    while len(panels)<6: panels.append(np.full_like(panels[0],245))
    cv2.imwrite(str(OUT/'tiled_rejection_examples.jpg'),np.concatenate([np.concatenate(panels[:3],axis=1),np.concatenate(panels[3:],axis=1)],axis=0))
    marked=image.copy()
    for name,x,y,r in points:
        cv2.circle(marked,(x,y),3,(0,255,255),-1);cv2.putText(marked,name,(x+4,y-3),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),1)
    cv2.imwrite(str(OUT/'target_locations.jpg'),cv2.resize(marked[147:449,96:393],(891,906)))
    model=build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml','/home/fyandun/sam2.1_hiera_large.pt',device='cuda',apply_postprocessing=False)
    predictor=SAM2ImagePredictor(model)
    rows=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        predictor.set_image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        for result,(name,x,y,r) in zip(results,points):
            masks,scores,_=predictor.predict(point_coords=np.array([[x,y]]),point_labels=np.array([1]),multimask_output=True)
            result['point_prompt_scores']=scores.tolist();result['point_prompt_areas']=[int(m.sum()) for m in masks]
            cols=[]
            for option,(mask,score) in enumerate(zip(masks,scores)):
                patch=image[y-40:y+40,x-40:x+40].copy()
                cs,_=cv2.findContours(mask[y-40:y+40,x-40:x+40].astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(patch,cs,-1,(0,255,0),1);cv2.circle(patch,(40,40),1,(0,0,255),-1)
                patch=cv2.resize(patch,(240,240));head=np.full((45,240,3),245,np.uint8)
                cv2.putText(head,f'{name}, option {option+1}, score {score:.2f}',(4,27),cv2.FONT_HERSHEY_SIMPLEX,.44,(0,0,0),1)
                cols.append(np.concatenate([head,patch]))
            rows.append(np.concatenate(cols,axis=1))
            print(name,result['best_local_proposal'],result['point_prompt_scores'],flush=True)
    cv2.imwrite(str(OUT/'point_prompt_options.jpg'),np.concatenate(rows,axis=0))
    (OUT/'target_audit.json').write_text(json.dumps({'note':'Five visually selected missed berries; local proposal ranking uses point containment, centre distance and approximate berry area. Reasons trace original tiled selection with max native area 1500 and original colour/shape thresholds. Point prompts are manual diagnostics, not automatic detections.','targets':results},indent=2)+'\n')


def probe_tile_quality():
    from berry_reconstruction.berry_masks import berry_colour_mask,shape_stats
    image=cv2.imread(str(ROOT/'data/elena_IMG4679/undistorted/images/frame00311.jpg'))
    rgb=cv2.cvtColor(cv2.resize(image,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)[716:1740,716:1740],cv2.COLOR_BGR2RGB)
    model=build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml','/home/fyandun/sam2.1_hiera_large.pt',device='cuda',apply_postprocessing=False)
    gen=SAM2AutomaticMaskGenerator(model,points_per_side=48,points_per_batch=8,pred_iou_thresh=.70,stability_score_thresh=.80,crop_n_layers=0,min_mask_region_area=30)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        masks=gen.generate(rgb)
    np.savez_compressed(OUT/'tile6_relaxed.npz',packed=np.packbits(np.stack([m['segmentation'] for m in masks]),axis=-1),shape=rgb.shape[:2],iou=[m['predicted_iou'] for m in masks],stability=[m['stability_score'] for m in masks])
    records=[]
    for name,x,y in [('B',280,259)]:
        px,py=x*4-716,y*4-716
        local=[]
        for m in masks:
            seg=m['segmentation']; area=int(seg.sum())/16
            if not seg[py,px] or not 15<area<2000: continue
            yy,xx=np.nonzero(seg);cx=xx.mean()/4+179;cy=yy.mean()/4+179
            if np.hypot(cx-x,cy-y)>20:continue
            local.append({'area_native':area,'cx':cx,'cy':cy,'predicted_iou':m['predicted_iou'],'stability_score':m['stability_score'],'colour_fraction':float(berry_colour_mask(rgb)[seg].mean()),'shape':shape_stats(seg)})
        records.append({'target':name,'relaxed_local_proposals':local})
    (OUT/'tile_quality_probe.json').write_text(json.dumps({'settings':{'iou':.70,'stability':.80,'points_per_side':48},'raw_masks':len(masks),'targets':records},indent=2)+'\n')
    print('Relaxed tile quality:',records,flush=True)


def test_quality_saturation(quality_sweep=False):
    """Change predicted IoU only, then saturation; replay identical proposals."""
    from berry_reconstruction.berry_masks import detect_tiled
    dest=OUT/('quality_sweep' if quality_sweep else 'quality_saturation')
    dest.mkdir(exist_ok=True)
    image_path=ROOT/'data/elena_IMG4679/undistorted/images/frame00311.jpg'
    image=cv2.imread(str(image_path))
    rgb=cv2.cvtColor(cv2.resize(image,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB)
    model=build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml','/home/fyandun/sam2.1_hiera_large.pt',device='cuda',apply_postprocessing=False)
    generator=SAM2AutomaticMaskGenerator(model,points_per_side=48,points_per_batch=8,pred_iou_thresh=.60,stability_score_thresh=.90,crop_n_layers=0,min_mask_region_area=30)
    class Replay:
        def __init__(self, quality): self.index=0;self.quality=quality
        def generate(self,tile):
            j=self.index;self.index+=1
            if self.quality==.88: path=ROOT/'outputs/berries/context_comparison_20261106'/f'frame00311_tiled_{j:02d}.npz'
            elif self.quality==.60: path=OUT/'quality_saturation'/f'quality60_tile_{j:02d}.npz'
            else: path=dest/f'quality{round(self.quality*100)}_tile_{j:02d}.npz'
            if path.exists():
                z=np.load(path);masks=np.unpackbits(z['packed'],axis=-1)[...,:tile.shape[1]].astype(bool)
                records=[{'segmentation':m} for m in masks]
            else:
                generator.pred_iou_thresh=self.quality
                records=generator.generate(tile)
                np.savez_compressed(path,packed=np.packbits(np.stack([m['segmentation'] for m in records]),axis=-1),shape=tile.shape[:2],iou=[m['predicted_iou'] for m in records],stability=[m['stability_score'] for m in records])
            print(f'quality {self.quality:.2f}: tile {j+1}/15, {len(records)} SAM masks',flush=True)
            return records
    settings={'points_per_side':48,'points_per_batch':8,'stability_score_thresh':.90,'upscale':4,'tile':1024,'overlap':.3,'min_area_processed':250,'max_area_original':1500,'colour_ratio':.5,'hue_lo':125,'hue_hi':8,'val_lo':25,'val_hi':240,'circularity':.70,'solidity':.88,'keep_fraction':.7,'candidate_order':'smallest','precision':'bfloat16 autocast'}
    summary={'image':str(image_path),'fixed_settings':settings,'note':'Only predicted-IoU cutoff changes first; then saturation. Counts are candidates, not verified accuracy. Original tiled berry selector/deduplication retained.','variants':[]}
    panels=[];baseline=None
    targets=json.loads((OUT/'target_audit.json').read_text())['targets']
    trials=([(f'quality{round(q*100)}_sat25',q,25) for q in (.60,.50,.40,.30)] if quality_sweep else [('baseline',.88,50),('quality60',.60,50),('quality60_sat25',.60,25)])
    if quality_sweep: summary['note']='Only predicted-IoU cutoff changes. Saturation 25 and stability 0.90 fixed. First variant is the user-preferred reference. Counts are not verified accuracy.'
    for name,quality,sat in trials:
        selector=dict(min_area=250,max_area_frac=1500*16/1024**2,color_ratio=.5,min_circ=.70,min_solidity=.88,keep_frac=.7,colour={'sat_min':sat})
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            berries=detect_tiled(rgb,Replay(quality),1024,.3,selector,torch)
        if baseline is None:baseline=berries
        overlay=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);records=[]
        for i,b in enumerate(berries,1):
            mask=np.zeros(rgb.shape[:2],np.uint8);mask[b['py'],b['px']]=1
            new=name!='baseline' and not any((b['cx']-k['cx'])**2+(b['cy']-k['cy'])**2<(.6*min(b['r_px'],k['r_px']))**2 for k in baseline)
            cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay,cs,-1,(0,255,255) if new else (0,255,0),2)
            records.append({'id':i,**{k:v for k,v in b.items() if k not in ('px','py')},'cx_orig':b['cx']/4,'cy_orig':b['cy']/4,'r_px_orig':b['r_px']/4})
        cv2.imwrite(str(dest/f'{name}_full.jpg'),cv2.resize(overlay,(1600,round(overlay.shape[0]*1600/overlay.shape[1]))))
        (dest/f'{name}_berries.json').write_text(json.dumps({'image':image_path.name,'orig_size':[image.shape[1],image.shape[0]],'processed_size':[rgb.shape[1],rgb.shape[0]],'berries':records},indent=1)+'\n')
        roi=[b for b in records if 96<=b['cx_orig']<393 and 147<=b['cy_orig']<449]
        view=cv2.resize(overlay[147*4:449*4,96*4:393*4],(600,round(302*600/297)))
        header=np.full((80,600,3),245,np.uint8)
        cv2.putText(header,f'Quality {quality:.2f}, saturation {sat}: {len(roi)} in ROI',(8,29),cv2.FONT_HERSHEY_SIMPLEX,.58,(0,0,0),1)
        cv2.putText(header,'Green: baseline match; yellow: new candidate',(8,57),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),1)
        panels.append(np.concatenate([header,view]))
        matches={}
        for t in targets:
            x,y=t['point_xy']
            nearby=[b for b in records if np.hypot(b['cx_orig']-x,b['cy_orig']-y)<max(12,.8*b['r_px_orig'])]
            matches[t['target']]=[{'id':b['id'],'cx':b['cx_orig'],'cy':b['cy_orig'],'r':b['r_px_orig']} for b in nearby]
        entry={'name':name,'pred_iou_thresh':quality,'sat_min':sat,'full_image_candidates':len(records),'roi_candidates':len(roi),'near_audited_points':matches}
        summary['variants'].append(entry)
        (dest/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        comparison=np.concatenate([np.concatenate(panels[:2],axis=1),np.concatenate(panels[2:],axis=1)],axis=0) if len(panels)==4 else np.concatenate(panels,axis=1)
        cv2.imwrite(str(dest/'bunch_comparison.jpg'),comparison)
        print('RESULT',json.dumps(entry),flush=True)
    print('Saved:',dest,flush=True)


def test_neighbor_shapes(frame=311, generator=None, roi=None, mask_observer=None, render=True):
    """Diagnostic second pass: relaxed shape only near fixed strict detections."""
    from berry_reconstruction.berry_masks import detect_tiled, select_berries, berry_colour_mask, shape_stats
    from scipy import ndimage
    from scipy.spatial import cKDTree
    name=f'frame{frame:05d}'
    dest=(OUT/'neighbor_shape_review') if frame==311 else OUT.parent/'cross_frame_review'/name
    dest.mkdir(parents=True,exist_ok=True)
    source=(OUT/'quality_sweep') if frame==311 else dest/'sam_cache'
    source.mkdir(exist_ok=True)
    roi=(96,147,393,449) if roi is None else roi
    image=cv2.imread(str(ROOT/'data/elena_IMG4679/undistorted/images'/(name+'.jpg')))
    if image is None: raise FileNotFoundError(name)
    rgb=cv2.cvtColor(cv2.resize(image,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB)
    H,W=rgb.shape[:2]
    class Replay:
        def __init__(self,quality):self.index=0;self.quality=quality
        def generate(self,tile):
            path=source/f'quality{self.quality}_tile_{self.index:02d}.npz';self.index+=1
            if not path.exists():
                if generator is None:raise FileNotFoundError(path)
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    proposals=generator.generate(tile)
                np.savez_compressed(path,packed=np.packbits(np.stack([m['segmentation'] for m in proposals]),axis=-1),shape=tile.shape[:2],iou=[m['predicted_iou'] for m in proposals],stability=[m['stability_score'] for m in proposals])
            z=np.load(path);m=np.unpackbits(z['packed'],axis=-1)[...,:tile.shape[1]].astype(bool)
            print(name,'SAM tile',self.index,'masks',len(m),flush=True)
            return [{'segmentation':s} for s in m]
    selector=dict(min_area=250,max_area_frac=24000/1024**2,color_ratio=.5,colour={'sat_min':25},min_circ=.7,min_solidity=.88,keep_frac=.7)
    strict=detect_tiled(rgb,Replay(30),1024,.3,selector)
    print('Strict reference:',len(strict),flush=True)
    claimed=np.zeros((H,W),bool)
    for b in strict:claimed[b['py'],b['px']]=True
    centres=np.array([[b['cx'],b['cy']] for b in strict]).reshape(-1,2);radii=np.array([b['r_px'] for b in strict]);tree=cKDTree(centres)
    xs=list(range(0,W-1024+1,716));ys=list(range(0,H-1024+1,716))
    if xs[-1]+1024<W:xs.append(W-1024)
    if ys[-1]+1024<H:ys.append(H-1024)
    eligible=[]
    for j,(oy,ox) in enumerate((y,x) for y in ys for x in xs):
        tile=rgb[oy:oy+1024,ox:ox+1024];masks=Replay(30);masks.index=j;masks=masks.generate(tile)
        colour=berry_colour_mask(tile,sat_min=25);keep=[]
        for m in masks:
            seg=m['segmentation'];area=int(seg.sum())
            if not 250<=area<=24000 or colour[seg].mean()<.5:continue
            free=seg & ~claimed[oy:oy+1024,ox:ox+1024]
            if free.sum()<.7*area:continue
            closed=ndimage.binary_closing(free,structure=np.ones((3,3)));lab,n=ndimage.label(closed)
            if not n:continue
            sizes=ndimage.sum(closed,lab,range(1,n+1));piece=lab==int(np.argmax(sizes))+1
            if piece.sum()<250:continue
            shape=shape_stats(piece)
            if shape is None or (shape[0]>=.7 and shape[1]>=.88):continue
            yy,xx=np.nonzero(piece);centre=np.array([xx.mean()+ox,yy.mean()+oy]);r=np.sqrt(piece.sum()/np.pi)
            nearby=tree.query_ball_point(centre,1.4*(r+radii.max())) if len(radii)>=2 else []
            neighbors=[k for k in nearby if np.linalg.norm(centres[k]-centre)<=1.4*(r+radii[k])]
            if len(neighbors)<2:continue
            keep.append({'segmentation':free})
        eligible.append((oy,ox,keep))
        print('Prepared tile',j+1,'eligible shape-rejected masks',len(keep),flush=True)
    def dedup(items):
        out=[]
        for b in sorted(items,key=lambda b:-b['circularity']):
            if all((b['cx']-k['cx'])**2+(b['cy']-k['cy'])**2>(.6*min(b['r_px'],k['r_px']))**2 for k in out):out.append(b)
        return out
    panels=[];report={'image':name+'.jpg','roi_xyxy':roi,'fixed':{'pred_iou_thresh':.30,'stability':.90,'saturation':25,'min_area':250,'max_area_original':1500,'strict_shape':[.70,.88],'keep_fraction':.7},'rule':'Preserve all strict detections. Recovery candidates must retain >=70% original unclaimed pixels, fail strict shape, pass unchanged size/colour checks, and have at least 2 strict centres within 1.4*(candidate radius + neighbour radius). Recovery uses original smallest-first selector and tile-border/deduplication rules. No recovered mask becomes a neighbour anchor.','variants':[]}
    for name,circ,sol in [('strict',.7,.88),('mild',.6,.85),('permissive',.5,.8)]:
        additions=[]
        if name!='strict':
            for oy,ox,masks in eligible:
                for b in select_berries(rgb[oy:oy+1024,ox:ox+1024],masks,**dict(selector,min_circ=circ,min_solidity=sol)):
                    if b['circularity']>=.7 and b['solidity']>=.88:continue
                    yy,xx=np.nonzero(b.pop('mask'))
                    if xx.min()<=2 or yy.min()<=2 or xx.max()>=1021 or yy.max()>=1021:continue
                    b['py'],b['px']=yy+oy,xx+ox;b['cx']+=ox;b['cy']+=oy;additions.append(b)
            additions=dedup(additions)
        allberries=strict+additions
        if mask_observer is not None:mask_observer(frame,name,allberries,len(strict),roi)
        if not render:
            x0,y0,x1,y1=roi
            report['variants'].append({'name':name,'full_image_count':len(allberries),'roi_count':sum(x0<=b['cx']/4<x1 and y0<=b['cy']/4<y1 for b in allberries),'added':len(additions)})
            continue
        overlay=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);records=[]
        for i,b in enumerate(allberries,1):
            mask=np.zeros((H,W),np.uint8);mask[b['py'],b['px']]=1
            cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay,cs,-1,(0,255,0) if i<=len(strict) else (0,255,255),2)
            records.append({'id':i,'recovered':i>len(strict),**{k:v for k,v in b.items() if k not in ('py','px')},'cx_orig':b['cx']/4,'cy_orig':b['cy']/4,'r_px_orig':b['r_px']/4})
        cv2.imwrite(str(dest/f'{name}_full.jpg'),cv2.resize(overlay,(1600,round(H*1600/W))))
        (dest/f'{name}_berries.json').write_text(json.dumps({'image':f'frame{frame:05d}.jpg','orig_size':[image.shape[1],image.shape[0]],'processed_size':[W,H],'berries':records},indent=1)+'\n')
        x0,y0,x1,y1=roi
        roi_count=sum(x0<=b['cx']/4<x1 and y0<=b['cy']/4<y1 for b in allberries)
        patch=cv2.resize(overlay[y0*4:y1*4,x0*4:x1*4],(600,round((y1-y0)*600/(x1-x0))));head=np.full((75,600,3),245,np.uint8)
        cv2.putText(head,f'{name}: {roi_count} in ROI, {len(additions)} added overall',(8,28),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1)
        cv2.putText(head,f'Near-neighbour shape: circularity {circ:.2f}, solidity {sol:.2f}',(8,54),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
        panels.append(np.concatenate([head,patch]));report['variants'].append({'name':name,'recovery_shape':[circ,sol],'full_image_count':len(allberries),'roi_count':roi_count,'added':len(additions)})
        (dest/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(report['variants'][-1],flush=True)
        cv2.imwrite(str(dest/'bunch_comparison.jpg'),np.concatenate(panels,axis=1))
    if frame!=311 or not render:return report
    # Check the two cases previously described as overlapping; no error labels inferred.
    prior=detect_tiled(rgb,Replay(40),1024,.3,selector)
    cases=[];rows=[]
    for x,y in [(782,205),(625,308)]:
        target=min(prior,key=lambda b:np.hypot(b['cx']/4-x,b['cy']/4-y))
        others=[b for b in prior if b is not target and np.hypot(b['cx']-target['cx'],b['cy']-target['cy'])<b['r_px']+target['r_px']]
        def key(b):return b['py']*W+b['px']
        a=key(target);comparisons=[]
        for other in others:
            n=len(np.intersect1d(a,key(other),assume_unique=True));comparisons.append({'other_xy':[other['cx']/4,other['cy']/4],'intersection_pixels':n,'fraction_of_smaller':n/min(len(a),len(other['px']))})
        canvas=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        for b,col in [(target,(0,255,255))]+[(b,(0,255,0)) for b in others]:
            mask=np.zeros((H,W),np.uint8);mask[b['py'],b['px']]=1;cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(canvas,cs,-1,col,2)
        plain=cv2.resize(image[max(0,y-28):y+28,max(0,x-28):x+28],(280,280));view=cv2.resize(canvas[(y-28)*4:(y+28)*4,(x-28)*4:(x+28)*4],(280,280))
        header=np.full((50,560,3),245,np.uint8);cv2.putText(header,f'Original concern near ({x},{y}); yellow vs green',(6,29),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
        rows.append(np.concatenate([header,np.concatenate([plain,view],axis=1)]));cases.append({'point':[x,y],'target_xy':[target['cx']/4,target['cy']/4],'comparisons':comparisons})
    cv2.imwrite(str(dest/'previous_overlap_concerns.jpg'),np.concatenate(rows,axis=0));(dest/'previous_overlap_concerns.json').write_text(json.dumps(cases,indent=2)+'\n')
    print('Prior overlap concerns:',cases,flush=True)
