// Power and energy for a GPU cluster: servers of eight GPUs, a facility overhead (PUE), and a year of running.

export type PowerIn = { gpus: number; serverKW: number; load: number; perRack: number; pue: number; centsPerKWh: number };

export function powerBudget(p: PowerIn) {
  const servers = Math.ceil(p.gpus / 8);
  const itKW = servers * p.serverKW * p.load;            // average draw of the IT equipment
  const facilityKW = itKW * p.pue;                       // plus cooling, power conversion and the rest
  const racks = Math.ceil(servers / p.perRack);
  const rackKW = p.perRack * p.serverKW;                 // per rack at maximum draw
  const hours = 8760;
  const mwhYear = (facilityKW * hours) / 1000;
  const costYear = facilityKW * hours * (p.centsPerKWh / 100);
  return { servers, itKW, facilityKW, overheadKW: facilityKW - itKW, racks, rackKW, mwhYear, costYear };
}
