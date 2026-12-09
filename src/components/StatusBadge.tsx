import { STATUS_LABEL } from '../content.ts';

export function StatusBadge({ status }: { status: string }) {
  return <span class={`badge badge-${status}`} title={STATUS_LABEL[status]}>{status}</span>;
}
