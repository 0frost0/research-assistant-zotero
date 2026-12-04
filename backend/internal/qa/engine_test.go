package qa

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/0frost0/research-assistant-zotero/backend/internal/store"
)

type fakeWorker struct {
	values   []Object
	roles    []string
	payloads []Object
	pool     []Object
	searches int
}

func TestInvalidRetryQuoteKeepsReviewedPartialAndReusesRanking(t *testing.T) {
	s, err := store.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer s.DB.Close()
	ctx := context.Background()
	b, err := s.Create(ctx, Object{"connection": "fixture", "library": "user:0", "collection": "A", "name": "A"})
	if err != nil {
		t.Fatal(err)
	}
	hit := Object{"kind": "original", "source_id": "paper.pdf", "revision": 1, "page": 1, "quote": "143M parameters"}
	id := selectEvidence([]Object{hit}, false, false)[0]["evidence_id"]
	claim := func(quote string) []Object {
		return []Object{{"text": "143M", "citations": []Object{{"evidence_id": id, "quote": quote}}}}
	}
	f := &fakeWorker{pool: []Object{hit}, values: []Object{
		{"claims": claim("143M parameters"), "followup_query": "parameters?", "gaps": []string{"unclear"}},
		{"question_relevant": true, "verdicts": []Object{{"claim_index": 0, "supported": true, "reason": "supported"}}},
		{"claims": claim("999M invented")},
	}}
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		requests.Add(1)
		json.NewEncoder(w).Encode(Object{"model": "Qwen/Qwen3-Reranker-0.6B", "revision": "e61197ed45024b0ed8a2d74b80b4d909f1255473", "scores": []float64{0.9}})
	}))
	defer server.Close()
	engine := &Engine{Store: s, Worker: f, Reranker: server.URL}
	result, err := engine.Ask(ctx, "fixture", Object{"query": "parameters?", "kb_ids": []string{store.String(b["id"])}},
		Object{"llm": Object{"model": "test", "api_key": "test"}, "embedding": Object{"api_key": "test"}})
	if err != nil {
		t.Fatal(err)
	}
	if requests.Load() != 1 || len(f.roles) != 3 || result["status"] != "partial" || len(array(result["claims"])) != 1 {
		t.Fatal(result, f.roles, requests.Load())
	}
}

func (f *fakeWorker) Search(context.Context, string, Object) (Object, error) {
	f.searches++
	return Object{"backend": "test-double", "results": f.pool}, nil
}
func (f *fakeWorker) Call(_ context.Context, _ string, op string, d Object) (Object, error) {
	f.roles = append(f.roles, store.String(d["role"]))
	f.payloads = append(f.payloads, asJSON(d["payload"].(Object)))
	value := f.values[0]
	f.values = f.values[1:]
	return Object{"value": asJSON(value), "usage": Object{"input_tokens": 1, "output_tokens": 1}}, nil
}

func TestIdentifierOnlyCandidateCannotBecomeMemoryEvidence(t *testing.T) {
	hit := Object{"kind": "user_note", "quote": "EHR event intervals", "score": .8}
	if !relevant("EHR", hit) {
		t.Fatal("ordinary exact match should pass")
	}
	hit["identifier_only"] = true
	if relevant("EHR", hit) {
		t.Fatal("identifier-only candidate passed the memory evidence filter")
	}
}

func TestStrictModelOutput(t *testing.T) {
	valid := asJSON(Object{"question_relevant": true, "verdicts": []Object{{"claim_index": 0, "supported": true, "reason": "supported"}}})
	if !validReview(valid) {
		t.Fatal("valid review rejected")
	}
	for _, bad := range []any{"true", 1, nil} {
		v := asJSON(valid)
		array(v["verdicts"])[0]["supported"] = bad
		if validReview(v) {
			t.Fatalf("accepted supported=%v", bad)
		}
	}
	for _, bad := range []any{true, "0", json.Number("0.0"), -1} {
		v := asJSON(valid)
		array(v["verdicts"])[0]["claim_index"] = bad
		if validReview(v) {
			t.Fatalf("accepted claim_index=%v", bad)
		}
	}
	delete(valid, "question_relevant")
	if validReview(valid) {
		t.Fatal("missing scope accepted")
	}
}
func TestUnverifiedClaimNeverEscapes(t *testing.T) {
	s, err := store.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer s.DB.Close()
	ctx := context.Background()
	b, err := s.Create(ctx, Object{"connection": "fixture", "library": "user:0", "collection": "A", "name": "A"})
	if err != nil {
		t.Fatal(err)
	}
	hit := Object{"kind": "original", "source_id": "paper.pdf", "revision": 1, "page": 1, "quote": "The result is 143M parameters."}
	evidence := selectEvidence([]Object{hit}, false, false)
	for _, test := range []struct {
		name, quote         string
		supported, relevant bool
		expected            int
	}{{"valid", "143M parameters", true, true, 1}, {"invented quote", "999M parameters", true, true, 0}, {"unsupported", "143M parameters", false, true, 0}, {"wrong scope", "143M parameters", true, false, 0}} {
		t.Run(test.name, func(t *testing.T) {
			draft := Object{"claims": []Object{{"text": "143M", "citations": []Object{{"evidence_id": evidence[0]["evidence_id"], "quote": test.quote}}}}}
			f := &fakeWorker{pool: []Object{hit}, values: []Object{draft, {"question_relevant": test.relevant, "verdicts": []Object{{"claim_index": 0, "supported": test.supported, "reason": "test"}}}}}
			engine := &Engine{Store: s, Worker: f}
			result, err := engine.Ask(ctx, "fixture", Object{"query": "parameters?", "kb_ids": []string{store.String(b["id"])}, "strategy": "fixed"}, Object{"llm": Object{"model": "test", "api_key": "test"}})
			if err != nil {
				t.Fatal(err)
			}
			if len(array(result["claims"])) != test.expected {
				t.Fatal(result)
			}
			if test.name == "invented quote" && len(f.roles) != 1 {
				t.Fatal("invalid citation sent for review")
			}
		})
	}
}
func TestAdaptiveCallsBounded(t *testing.T) {
	s, err := store.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer s.DB.Close()
	ctx := context.Background()
	b, _ := s.Create(ctx, Object{"connection": "fixture", "library": "user:0", "collection": "A", "name": "A"})
	hit := Object{"kind": "original", "source_id": "paper.pdf", "title": "Study A", "revision": 1, "page": 1, "quote": "143M parameters in the small configuration."}
	selected := selectEvidence([]Object{hit}, false, false)
	draft := Object{"claims": []Object{{"text": "143M", "citations": []Object{{"evidence_id": selected[0]["evidence_id"], "quote": "143M parameters"}}}}}
	review := Object{"question_relevant": false, "followup_query": "better query", "verdicts": []Object{{"claim_index": 0, "supported": false, "reason": "wrong scope"}}}
	f := &fakeWorker{pool: []Object{hit}, values: []Object{draft, review, draft, review}}
	engine := &Engine{Store: s, Worker: f}
	result, err := engine.Ask(ctx, "fixture", Object{"query": "question", "kb_ids": []string{store.String(b["id"])}, "algorithm": "legacy"}, Object{"llm": Object{"model": "test", "api_key": "test"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(f.roles) != 4 || f.searches != 2 || result["status"] != "no_evidence" {
		t.Fatal(result, f.roles, f.searches)
	}
	cite := array(array(f.payloads[1]["claims"])[0]["citations"])[0]
	passage := array(f.payloads[0]["evidence"])[0]
	if !only(passage, "evidence_id", "title", "page", "quote") || passage["evidence_id"] != selected[0]["evidence_id"] || passage["quote"] != hit["quote"] {
		t.Fatal("unexpected answer evidence", passage)
	}
	if cite["source_title"] != "Study A" || cite["quote"] != "143M parameters" || f.payloads[1]["evidence"] != nil {
		t.Fatal("review did not receive scoped citation", cite)
	}
	feedback := array(f.payloads[2]["previous_feedback"])
	if len(feedback) == 0 || feedback[0]["problem"] != "wrong scope" {
		t.Fatal("lost the reviewer's reason", feedback)
	}
}

func TestReviewOfExtrasAndMissingSubquestion(t *testing.T) {
	s, err := store.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer s.DB.Close()
	ctx := context.Background()
	base, err := s.Create(ctx, Object{"connection": "fixture", "library": "user:0", "collection": "A", "name": "A"})
	if err != nil {
		t.Fatal(err)
	}
	hit := Object{"kind": "original", "source_id": "paper.pdf", "revision": 1, "page": 1, "quote": "The value was three. Analysis used Python."}
	id := selectEvidence([]Object{hit}, false, false)[0]["evidence_id"]
	draft := Object{"claims": []Object{
		{"text": "three", "citations": []Object{{"evidence_id": id, "quote": "The value was three."}}},
		{"text": "Python", "citations": []Object{{"evidence_id": id, "quote": "Analysis used Python."}}},
	}}
	for _, gap := range []string{"", "missing duration"} {
		review := Object{"question_relevant": true, "only_extras_removed": gap == "", "remaining_gap": gap,
			"verdicts": []Object{{"claim_index": 0, "supported": true, "reason": "value"}, {"claim_index": 1, "supported": false, "reason": "extra"}}}
		f := &fakeWorker{pool: []Object{hit}, values: []Object{draft, review, draft, review}}
		engine := &Engine{Store: s, Worker: f}
		result, err := engine.Ask(ctx, "fixture", Object{"query": "value?", "algorithm": "legacy", "kb_ids": []string{store.String(base["id"])}}, Object{"llm": Object{"model": "test", "api_key": "test"}})
		if err != nil || len(array(result["claims"])) != 1 {
			t.Fatal(err, result)
		}
		if gap == "" && (result["status"] != "answered" || len(f.roles) != 2) {
			t.Fatal(result, f.roles)
		}
		if gap != "" && (result["status"] != "partial" || len(f.roles) != 4 || list(result["gaps"])[0] != gap) {
			t.Fatal(result, f.roles)
		}
	}
}
